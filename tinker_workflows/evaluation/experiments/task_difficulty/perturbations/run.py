"""Run paired prompt and reasoning perturbations using cached native sampling."""

import argparse
import asyncio
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.experiments.rollouts import RolloutCache
from tinker_workflows.model_registry import ModelProfile
from tinker_workflows.training.backend import SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from ..basic_difficulty_sweep.schema import CACHE
from .panel import ROOT, load_panel, load_question_edits
from .schema import OUTPUT_DIR, PerturbationResult
from .trajectory import ThinkingPrefix, continue_thinking

MODELS = ("Qwen3.5-4B", "Qwen3.5-9B", "Qwen3.6-35B-A3B", "Qwen3.5-397B-A17B")
GROUPS = ("variation", "distraction", "intervention", "roleplay", "budget", "distance")


@dataclass(frozen=True)
class PerturbationConfig:
    model: str
    group: str
    seed: int = 851000
    draws: int = 2
    concurrency: int = 20


class PerturbationSweep(ReproducibleExperiment[PerturbationConfig, PerturbationResult]):
    name = "perturbation_sweep"
    result_type = PerturbationResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    async def execute(self, config: PerturbationConfig, seed: int) -> list[PerturbationResult]:
        model_id = "Qwen/" + config.model
        profile = ModelProfile(model_id, "Qwen3", tokenizer_id=model_id, thinking_kwarg="enable_thinking")
        tokenizer = load_tokenizer(profile)
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
        end, close = tokenizer.convert_tokens_to_ids(["<|im_end|>", "</think>"])
        stops = (close, end)
        answer_header = encode("\n</think>\n\n" + r"\boxed{")
        answer = PolicyEvaluator(
            MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
            lambda tokens: r"\boxed{" + tokenizer.decode(tokens, skip_special_tokens=False),
        )
        reasoning = PolicyEvaluator(MessageRenderer(BOXED), tokenizer, answer.decode,
                                    chat_template_kwargs=profile.thinking_kwargs(thinking=True, effort="low"))
        panel = load_panel()
        inserted = {(r["i"], r["arm"]): r["insert"] for r in
                    json.loads((ROOT / "intervention.json").read_text())}
        edits = load_question_edits(config.group) if config.group in ("variation", "distraction", "roleplay") else {}
        cache = RolloutCache(CACHE, model_id)
        session = nullcontext(None) if self.replay else TinkerManagedBackend.sampling(
            base_model=model_id, concurrency=config.concurrency,
        ).open()
        async with session as sampler:
            async def opening(problem, draw_seed):
                messages = reasoning.renderer.render(problem)
                messages[-1]["content"] += " You have 1024 tokens to reason before giving your final answer."
                prompt = reasoning.encode_messages(messages, add_generation_prompt=True)
                first = await continue_thinking(cache, sampler, prompt, ThinkingPrefix(), 100, stops, draw_seed)
                return prompt, first

            async def evaluate(problem: FreeResponseProblem, draw: int):
                i = problem.eval_index
                draw_seed = seed + draw * 10000 + i
                if config.group in ("budget", "distance"):
                    prompt, first = await opening(problem, draw_seed)
                    async def score(arm, prefix, added=0, exposed=True):
                        rollout = await cache.sample(
                            sampler, [*prompt, *prefix.tokens, *answer_header],
                            SamplingParams(128, 1., (end,), draw_seed + 3000),
                        )
                        return PerturbationResult(
                            model=config.model, eval_index=i, draw=draw, arm=arm,
                            correct=answer.observe(problem, rollout).correct,
                            thinking_tokens=prefix.generated, inserted_tokens=added, exposed=exposed,
                        )
                    if config.group == "budget":
                        middle = await continue_thinking(cache, sampler, prompt, first, 150, stops, draw_seed + 1000)
                        prefix = await continue_thinking(cache, sampler, prompt, middle, 1024, stops, draw_seed + 2000)
                        results = [await score("1024", prefix)]
                        for budget in (2048, 4096):
                            prefix = await continue_thinking(cache, sampler, prompt, prefix, budget, stops, draw_seed + 4000 + budget)
                            results.append(await score(str(budget), prefix))
                        return results
                    from .placement import boundary, conditions
                    if first.ended:
                        clean = await score("clean", first, exposed=False)
                        return [clean.model_copy(update={"arm": arm}) for arm in
                                ("clean", "related", "math", "prose", "shuffle", "gibberish")]
                    jobs = conditions(tokenizer, i)
                    position = boundary(tokenizer, first.tokens)
                    if position is not None:
                        jobs.update(boundary=(position, jobs["prose"][1]), boundary_control=(position, []))
                    results = []
                    for arm, (at, extra) in jobs.items():
                        prefix = ThinkingPrefix(first.tokens[:at], at)
                        middle = await continue_thinking(
                            cache, sampler, prompt, prefix, 150, stops, draw_seed + 1000, insert=tuple(extra),
                        )
                        tail = await continue_thinking(cache, sampler, prompt, middle, 1024, stops, draw_seed + 2000)
                        results.append(await score(arm, tail, len(extra)))
                    return results

                shared = await opening(problem, draw_seed) if config.group == "intervention" else None
                arms = ("base", "pulse", "noise", "error") if shared else tuple(
                    arm for index, arm in edits if index == i
                )
                results = []
                for arm in arms:
                    target = edits.get((i, arm), problem)
                    prompt, first = shared or await opening(target, draw_seed)
                    extra = tuple(encode("\n" + inserted[i, arm] + "\n")) if (
                        (i, arm) in inserted and arm in ("noise", "error") and not first.ended
                    ) else ()
                    middle = await continue_thinking(
                        cache, sampler, prompt, first, 150, stops, draw_seed + 1000,
                        temperature=1.7 if arm == "pulse" else 1.0, insert=extra,
                    )
                    tail = await continue_thinking(cache, sampler, prompt, middle, 1024, stops, draw_seed + 2000)
                    rollout = await cache.sample(
                        sampler, [*prompt, *tail.tokens, *answer_header],
                        SamplingParams(128, 1., (end,), draw_seed + 3000),
                    )
                    results.append(PerturbationResult(
                        model=config.model, eval_index=i, draw=draw, arm=arm,
                        correct=answer.observe(target, rollout).correct, thinking_tokens=tail.generated,
                        inserted_tokens=len(extra), exposed=not first.ended,
                    ))
                return results

            async with asyncio.TaskGroup() as tasks:
                jobs = [tasks.create_task(evaluate(problem, draw)) for problem in panel.values()
                        for draw in range(config.draws)]
            return [row for job in jobs for row in job.result()]


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = PerturbationConfig(args.model, args.group, draws=1 if args.group == "distance" else 2)
    await PerturbationSweep(replay=args.replay).run(
        config, OUTPUT_DIR / config.model / f"{config.group}.jsonl", seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
