"""Compare answer recoverability for natural problems and extended L1 problems."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
from math import log
from random import Random
from pathlib import Path
from statistics import mean

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.experiments.task_difficulty.forced_answer import ForcedAnswerEvaluator
from tinker_workflows.evaluation.experiments.task_difficulty.reasoning import ReasoningInterruption
from tinker_workflows.evaluation.formatting import InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.experiments.experiment import Prequels, ReproducibleExperiment
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.backend import SamplingParams
from tinker_workflows.training.evaluation import PolicyEvaluator

from ..compute_matching.configs import InterruptionProbeConfig
from ..compute_matching.natural_sampler import open_natural_sampler
from ..compute_matching.schema import BudgetResult, InterruptionProbeResult
from .calibration import CALIBRATION_STAGE
from .configs import ArithmeticInputs, build_arithmetic_probe_groups
from .schema import calibration_path, results_path


class ArithmeticExtension(ReproducibleExperiment[InterruptionProbeConfig, InterruptionProbeResult, ArithmeticInputs]):
    name = "arithmetic_extension"
    result_type = InterruptionProbeResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    def load_prequels(self, config: InterruptionProbeConfig, prequels: Prequels) -> ArithmeticInputs:
        (calibration,) = prequels.load(CALIBRATION_STAGE, calibration_path(config.model))
        return ArithmeticInputs(config, calibration)

    @classmethod
    def generate_artifacts(cls, results: list[InterruptionProbeResult], output_dir: Path) -> None:
        from .plot import plot

        plot(results, output_dir)

    async def execute(self, inputs: ArithmeticInputs, seed: int) -> list[InterruptionProbeResult]:
        config = inputs.config
        groups = build_arithmetic_probe_groups(inputs.calibration)
        # Assign seeds before launching tasks and pair identical problem IDs across groups.
        rng = Random(seed)
        problem_ids = sorted({problem.eval_index for _, _, problem in groups})
        draw_seeds = {
            (index, draw): rng.getrandbits(30)
            for index in problem_ids for draw in range(config.draws)
        }
        async with open_natural_sampler(
            config.model, thinking_effort=config.thinking_effort, concurrency=config.concurrency, replay=self.replay,
        ) as (sampler, reasoning, stops):
            tokenizer = reasoning.tokenizer
            interruption = ReasoningInterruption.from_tokenizer(
                tokenizer, config.answer_prefix, **reasoning.chat_template_kwargs,
            )
            answer = PolicyEvaluator(
                MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
                lambda tokens: config.answer_prefix + tokenizer.decode(tokens, skip_special_tokens=False),
            )
            answer_stops = tuple(dict.fromkeys((interruption.answer_stop_token, *stops)))

            async def evaluate(group: str, operations: int, problem: FreeResponseProblem, draw: int) -> InterruptionProbeResult:
                draw_seed = draw_seeds[problem.eval_index, draw]
                prompt = reasoning.prompt(problem)
                rollout = await sampler.sample_one(
                    prompt,
                    SamplingParams(config.reasoning_budget, config.temperature, stops, draw_seed),
                )
                tokens, logprobs = rollout.tokens, rollout.logprobs
                thinking = interruption.extract_thinking_tokens(tokens)
                start = len(interruption.thinking_header)
                thinking_logprobs = logprobs[start:start + len(thinking)]
                surprisal = -mean(thinking_logprobs) / log(2) if thinking_logprobs else 0.0
                # Probe the same natural thinking prefix at every cutoff, including zero.
                forced = ForcedAnswerEvaluator(interruption, answer, SamplingParams(
                    config.answer_budget, config.temperature, answer_stops,
                    draw_seed,
                ))
                probes = await forced.evaluate(sampler, problem, prompt, thinking, config.budgets)
                return InterruptionProbeResult(
                    group=group, extension_size=operations, draw=draw, eval_index=problem.eval_index,
                    completion_tokens=len(tokens), thinking_tokens=len(thinking), thinking_surprisal=surprisal,
                    capped=rollout.stop_reason == "length", correct=reasoning.correct(problem, rollout),
                    probes=[BudgetResult(budget=p.budget, thinking_tokens=p.thinking_tokens, correct=p.correct) for p in probes],
                )

            async with asyncio.TaskGroup() as tasks:
                results = [tasks.create_task(evaluate(group, operations, problem, draw))
                           for group, operations, problem in groups for draw in range(config.draws)]
            return [result.result() for result in results]


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = InterruptionProbeConfig(model=args.model)
    await ArithmeticExtension(replay=args.replay).run(
        config, results_path(config.model), seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
