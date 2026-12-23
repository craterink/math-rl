"""Sweep sampling temperatures on the same panel of math problems."""

import argparse
import asyncio
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from math import log
from statistics import mean

from tinker_workflows.data.problem import Problem
from tinker_workflows.data.selection import load_benchmark_panel
from tinker_workflows.evaluation.experiments.task_difficulty.reasoning import ReasoningInterruption
from tinker_workflows.evaluation.observations import Rollout
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.experiments.rollouts import RolloutCache
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.backend import TinkerManagedBackend

from .configs import TemperatureConfig
from .sampling import make_evaluator, sample_completion
from .schema import CACHE, TemperatureResult, results_path
from .signals import detect_divergence


class TemperatureSweep(ReproducibleExperiment[TemperatureConfig, TemperatureResult]):
    name = "temperature_divergence"
    result_type = TemperatureResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    async def execute(self, config: TemperatureConfig, seed: int) -> list[TemperatureResult]:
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
            async def evaluate(group: str, problem: Problem, temperature: float) -> TemperatureResult:
                rollout = await sample_completion(
                    sampler, cache, evaluator.prompt(problem), config=config, temperature=temperature,
                    stop_tokens=evaluator.stop_tokens, seed=config.sweep_seed + problem.eval_index,
                )
                # Grade the full sample and the first 4,096 tokens independently of the detector.
                observation = evaluator.observe(problem, rollout)
                prefix = Rollout(rollout.tokens[:4096], rollout.logprobs[:4096], rollout.stop_reason)
                correct_at_4096 = evaluator.correct(problem, prefix) if len(rollout.tokens) > 4096 else observation.correct
                signals = detect_divergence(
                    rollout.tokens, lambda tokens: evaluator.tokenizer.decode(tokens, skip_special_tokens=True),
                )
                # Measure thinking surprisal only on the independent T=1 reference draw.
                surprisal = None
                if temperature == 1.0:
                    thinking = interruption.extract_thinking_tokens(rollout.tokens)
                    start = len(interruption.thinking_header)
                    logprobs = rollout.logprobs[start:start + len(thinking)]
                    surprisal = -mean(logprobs) / log(2) if logprobs else None
                return TemperatureResult(
                    eval_index=problem.eval_index, group=group, temperature=temperature,
                    completion_tokens=observation.completion_tokens, capped=rollout.stop_reason == "length",
                    has_answer=observation.answer is not None, correct=observation.correct,
                    correct_at_4096=correct_at_4096, thinking_surprisal=surprisal, **asdict(signals),
                )

            async with asyncio.TaskGroup() as tasks:
                evaluations = [
                    tasks.create_task(evaluate(group, problem, temperature))
                    for group, problem in panel
                    for temperature in (
                        config.temperatures + config.extra_temperatures if group in config.extra_groups else config.temperatures
                    )
                ]
            return [evaluation.result() for evaluation in evaluations]


    @classmethod
    def generate_artifacts(cls, results: list[TemperatureResult], output_dir: Path) -> None:
        from .plot import plot

        plot(results, output_dir)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--replay", action="store_true", help="Regrade cached rollouts without sampling")
    args = parser.parse_args()
    config = TemperatureConfig(model=args.model)
    await TemperatureSweep(replay=args.replay).run(
        config, results_path(config.model), seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
