"""Compare reasoning and instant-answer performance across math difficulty levels."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import cast

from transformers import AutoTokenizer

from tinker_workflows.data.problem import Problem
from tinker_workflows.data.selection import load_benchmark_panel
from tinker_workflows.evaluation.decoding import make_response_decoder, make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.model_families import FAMILIES
from tinker_workflows.evaluation.observations import first_correct_token
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.training.backend import SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from .configs import DifficultyConfig
from tinker_workflows.experiments.rollouts import RolloutCache
from .schema import DifficultyResult, OUTPUT, results_path


def evaluators(config: DifficultyConfig):
    family = next((f for f in FAMILIES.values() if f.model == config.model), None)
    options = {"reasoning_effort": config.reasoning_effort} if config.reasoning_effort else {}
    stops = []
    if family:
        tokenizer = family.tokenizer()
        decode = make_response_decoder(tokenizer, response_start=family.visible_start)
        stops.extend(family.extra_stops)
    else:
        if config.model != DifficultyConfig().model:
            raise ValueError(f"Unsupported model {config.model.model_id}")
        from tml_renderers.renderers import Inkling2

        tokenizer = AutoTokenizer.from_pretrained(config.model.tokenizer_id, revision=config.model.tokenizer_revision)
        _, parser = Inkling2().render_for_completion([])
        decode = make_tml_response_decoder(parser)
    evaluator = family.evaluator if family else PolicyEvaluator
    reasoning = evaluator(
        MessageRenderer(BOXED), tokenizer, decode, chat_template_kwargs={**options, "enable_thinking": True} if family else options,
    )
    instant = evaluator(
        MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
        lambda tokens: config.instant_prefix + tokenizer.decode(tokens, skip_special_tokens=False),
        chat_template_kwargs={**options, "enable_thinking": False} if family else options,
    )
    reasoning_stops = (*reasoning.stop_tokens, *(tokenizer.convert_tokens_to_ids(s) for s in stops))
    instant_stops = reasoning_stops if family else (*reasoning_stops, tokenizer.convert_tokens_to_ids("<|end_message|>"))
    return reasoning, instant, reasoning_stops, instant_stops


class InklingDifficulty(ReproducibleExperiment[DifficultyConfig, DifficultyResult]):
    name = "inkling_difficulty"
    result_type = DifficultyResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    async def execute(
        self, config: DifficultyConfig, seed: int,
    ) -> list[DifficultyResult]:
        panel = list(load_benchmark_panel(config.panel, seed=seed))
        reasoning, instant, reasoning_stops, instant_stops = evaluators(config)
        cache = RolloutCache(OUTPUT.parent / "rollouts", config.model.model_id)
        session = nullcontext(None) if self.replay else TinkerManagedBackend.sampling(
            base_model=config.model.model_id, concurrency=config.concurrency,
        ).open()
        async with session as sampler:
            async def evaluate(group: str, problem: Problem) -> DifficultyResult:
                # Sample one full reasoning response.
                reasoning_rollout = await cache.sample(
                    sampler,
                    reasoning.prompt(problem),
                    SamplingParams(config.reasoning_budget, config.temperature, reasoning_stops, seed),
                )

                # Sample a separate instant answer, starting inside the answer box.
                instant_prompt = instant.prompt(problem, assistant_prefix=config.instant_prefix)
                if not instant.tokenizer.decode(instant_prompt).endswith(config.instant_prefix):
                    raise ValueError("Template failed to prefill the instant answer")
                instant_rollout = await cache.sample(
                    sampler,
                    instant_prompt, SamplingParams(config.instant_budget, config.temperature, instant_stops, seed),
                )

                # Grade both responses and measure the first correct reasoning token.
                reasoning_observation = reasoning.observe(
                    problem, reasoning_rollout, measurements={"first_correct_token": first_correct_token},
                )
                instant_observation = instant.observe(problem, instant_rollout)

                # Record the metrics for this problem.
                total_logprob = reasoning_observation.total_logprob
                if total_logprob is None:
                    raise ValueError(f"Missing or invalid log probabilities for {problem.eval_index}")
                return DifficultyResult(
                    eval_index=problem.eval_index, group=group, total_logprob=total_logprob,
                    completion_tokens=reasoning_observation.completion_tokens,
                    first_correct_token=cast(int | None, reasoning_observation.measurements["first_correct_token"]),
                    capped=reasoning_observation.stop_reason == "length",
                    final_correct=reasoning_observation.correct,
                    instant_correct=instant_observation.correct,
                )

            async with asyncio.TaskGroup() as tasks:
                evaluations = [tasks.create_task(evaluate(group, problem)) for group, problem in panel]
            return [evaluation.result() for evaluation in evaluations]


    @classmethod
    def generate_artifacts(cls, results: list[DifficultyResult], output_dir: Path) -> None:
        from .plot import plot

        plot(results, output_dir)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Regrade cached draws without Tinker access")
    parser.add_argument("--model", choices=["inkling", *FAMILIES], default="inkling")
    args = parser.parse_args()
    name = args.model
    config = DifficultyConfig()
    if name != "inkling":
        family = FAMILIES[name]
        config = DifficultyConfig(model=family.model, reasoning_effort=family.effort)
    output = results_path(name)
    await InklingDifficulty(replay=args.replay).run(config, output, seed=config.seed, configuration=asdict(config))


if __name__ == "__main__":
    asyncio.run(main())
