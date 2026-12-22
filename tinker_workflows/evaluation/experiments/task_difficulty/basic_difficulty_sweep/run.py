"""Compare reasoning and instant-answer performance across math difficulty levels."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import cast

from tinker_workflows.data.problem import Problem
from tinker_workflows.data.selection import load_benchmark_panel
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.model_profiles import MODEL_PROFILES, ModelProfile
from tinker_workflows.evaluation.observations import first_correct_token
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.training.backend import SamplingParams, TinkerManagedBackend

from tinker_workflows.experiments.rollouts import RolloutCache

from .configs import DifficultyConfig
from .schema import DifficultyResult, OUTPUT, results_path


def evaluators(profile: ModelProfile, prefix: str):
    tokenizer = profile.tokenizer()
    reasoning = profile.evaluator(
        MessageRenderer(BOXED), tokenizer, profile.decoder(tokenizer),
        chat_template_kwargs=profile.template_options(thinking=True),
    )
    instant = profile.evaluator(
        MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
        lambda tokens: prefix + tokenizer.decode(tokens, skip_special_tokens=False),
        chat_template_kwargs=profile.template_options(thinking=False),
    )
    stops = (*reasoning.stop_tokens, *(tokenizer.convert_tokens_to_ids(s) for s in profile.extra_stops))
    instant_stops = (*stops, *(tokenizer.convert_tokens_to_ids(s) for s in profile.instant_stops))
    return reasoning, instant, stops, instant_stops


class BasicDifficultySweep(ReproducibleExperiment[DifficultyConfig, DifficultyResult]):
    name = "basic_difficulty_sweep"
    result_type = DifficultyResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    async def execute(
        self, config: DifficultyConfig, seed: int,
    ) -> list[DifficultyResult]:
        panel = list(load_benchmark_panel(config.panel, seed=seed))
        profile = MODEL_PROFILES[config.model]
        reasoning, instant, reasoning_stops, instant_stops = evaluators(profile, config.instant_prefix)

        def params(budget: int, stops: tuple[int, ...]) -> SamplingParams:
            return SamplingParams(budget, config.temperature, stops, seed, top_p=config.top_p, top_k=config.top_k)

        cache = RolloutCache(OUTPUT.parent / "rollouts", profile.model.model_id)
        session = nullcontext(None) if self.replay else TinkerManagedBackend.sampling(
            base_model=profile.model.model_id, concurrency=config.concurrency,
        ).open()
        async with session as sampler:
            async def evaluate(group: str, problem: Problem) -> DifficultyResult:
                # Sample one full reasoning response.
                reasoning_rollout = await cache.sample(
                    sampler,
                    reasoning.prompt(problem),
                    params(config.reasoning_budget, reasoning_stops),
                )

                # Sample a separate instant answer, starting inside the answer box.
                instant_prompt = instant.prompt(problem, assistant_prefix=config.instant_prefix)
                if not instant.tokenizer.decode(instant_prompt).endswith(config.instant_prefix):
                    raise ValueError("Template failed to prefill the instant answer")
                instant_rollout = await cache.sample(
                    sampler,
                    instant_prompt, params(config.instant_budget, instant_stops),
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
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    args = parser.parse_args()
    config = DifficultyConfig(model=args.model)
    profile = MODEL_PROFILES[config.model]
    await BasicDifficultySweep(replay=args.replay).run(
        config, results_path(config.model), seed=config.seed,
        configuration={**asdict(config), "deployment": asdict(profile.model), "reasoning_effort": profile.effort},
    )


if __name__ == "__main__":
    asyncio.run(main())
