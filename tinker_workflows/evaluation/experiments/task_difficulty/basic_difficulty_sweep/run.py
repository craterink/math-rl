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
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.evaluation import PolicyEvaluator
from tinker_workflows.evaluation.observations import first_correct_token
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.training.backend import Rollout, SamplingParams, TinkerManagedBackend

from tinker_workflows.experiments.rollouts import RolloutCache

from .configs import DifficultyConfig
from .evaluators import evaluators
from .schema import DifficultyResult, CACHE, results_path


def grade_pair(
    group: str, problem: Problem, reasoning: PolicyEvaluator, instant: PolicyEvaluator,
    reasoning_rollout: Rollout, instant_rollout: Rollout,
) -> DifficultyResult:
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


class BasicDifficultySweep(ReproducibleExperiment[DifficultyConfig, DifficultyResult]):
    name = "basic_difficulty_sweep"
    result_type = DifficultyResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    async def execute(
        self, config: DifficultyConfig, seed: int,
    ) -> list[DifficultyResult]:
        panel = list(load_benchmark_panel(config.panel, seed=seed))
        model_id = MODEL_PROFILES[config.model].model_id
        reasoning, instant, stops = evaluators(config.model, config.instant_prefix, effort=config.thinking_effort,
            reasoning_thinking=config.reasoning_thinking, instant_thinking=config.instant_thinking)

        cache = RolloutCache(CACHE, model_id)
        session = nullcontext(None) if self.replay else TinkerManagedBackend.sampling(
            base_model=model_id, concurrency=config.concurrency,
        ).open()
        async with session as sampler:
            async def evaluate(group: str, problem: Problem) -> DifficultyResult:
                # Sample one full reasoning response.
                reasoning_rollout = await cache.sample(
                    sampler,
                    reasoning.prompt(problem),
                    SamplingParams(config.reasoning_budget, config.temperature, stops, seed),
                )

                # Sample a separate instant answer, starting inside the answer box.
                instant_prompt = instant.prompt(problem, assistant_prefix=config.instant_prefix)
                instant_rollout = await cache.sample(
                    sampler,
                    instant_prompt, SamplingParams(config.instant_budget, config.temperature, stops, seed),
                )

                return grade_pair(group, problem, reasoning, instant, reasoning_rollout, instant_rollout)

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
    model_id = MODEL_PROFILES[config.model].model_id
    await BasicDifficultySweep(replay=args.replay).run(
        config, results_path(config.model), seed=config.seed,
        configuration={**asdict(config), "deployment": model_id, "renderer_version": "0.5.2", "tokenizer_revision": MODEL_PROFILES[config.model].tokenizer_revision},
    )


if __name__ == "__main__":
    asyncio.run(main())
