"""Collect independent T=1 thinking lengths for matching problems."""

import argparse
import asyncio
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

from pydantic import Field

from tinker_workflows.data.problem import Problem
from tinker_workflows.data.selection import load_benchmark_panel
from tinker_workflows.evaluation.experiments.task_difficulty.reasoning import ReasoningInterruption
from tinker_workflows.experiments.results import ExperimentResult
from tinker_workflows.experiments.rollouts import RolloutCache
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.backend import TinkerManagedBackend

from .configs import TemperatureConfig
from .sampling import make_evaluator, sample_completion
from .schema import CACHE, ROOT


@dataclass(frozen=True)
class LengthConfig(TemperatureConfig):
    baseline_seed: int = 6300000
    draws: int = 3


class LengthResult(ExperimentResult):
    eval_index: int
    group: str
    draw: int
    thinking_tokens: int = Field(ge=0)
    censored: bool


def baselines_path(model: str) -> Path:
    return ROOT / model / "baselines.jsonl"


@dataclass(frozen=True)
class LengthCalibration:
    replay: bool = False

    async def execute(self, config: LengthConfig, seed: int) -> list[LengthResult]:
        panel = list(load_benchmark_panel(config.panel, seed=seed))
        evaluator = make_evaluator(config)
        interruption = ReasoningInterruption.from_tokenizer(
            evaluator.tokenizer, r"\boxed{", **evaluator.chat_template_kwargs,
        )
        profile = MODEL_PROFILES[config.model]
        cache = RolloutCache(CACHE, profile.model_id)
        session = nullcontext(None) if self.replay else TinkerManagedBackend.sampling(
            base_model=profile.model_id, concurrency=config.concurrency,
        ).open()
        async with session as sampler:
            async def measure(group: str, problem: Problem, draw: int) -> LengthResult:
                rollout = await sample_completion(
                    sampler, cache, evaluator.prompt(problem), config=config, temperature=1.0,
                    stop_tokens=evaluator.stop_tokens,
                    seed=config.baseline_seed + problem.eval_index + 100_000 * draw,
                )
                thinking = interruption.extract_thinking_tokens(rollout.tokens)
                return LengthResult(
                    eval_index=problem.eval_index, group=group, draw=draw,
                    thinking_tokens=len(thinking), censored=interruption.thinking_stop_token not in rollout.tokens,
                )

            async with asyncio.TaskGroup() as tasks:
                measurements = [
                    tasks.create_task(measure(group, problem, draw))
                    for group, problem in panel for draw in range(1, config.draws + 1)
                ]
            return [measurement.result() for measurement in measurements]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--replay", action="store_true", help="Measure cached rollouts without sampling")
    args = parser.parse_args()
    config = LengthConfig(model=args.model)
    stage = ExperimentStage("temperature_length_calibration", LengthResult, LengthCalibration(args.replay).execute)
    await stage.run(config, baselines_path(config.model), seed=config.seed, configuration=asdict(config))


if __name__ == "__main__":
    asyncio.run(main())
