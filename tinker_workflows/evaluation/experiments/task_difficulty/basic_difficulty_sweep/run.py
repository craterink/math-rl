"""Compare reasoning and instant-answer performance across math difficulty levels."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import cast

from tml_renderers.renderers import Inkling2

from tinker_workflows.data.problem import Problem
from tinker_workflows.data.selection import load_benchmark_panel
from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.observations import first_correct_token
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.training.backend import SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from tinker_workflows.experiments.rollouts import RolloutCache

from .configs import DifficultyConfig
from .schema import DifficultyResult, CACHE, results_path


class BasicDifficultySweep(ReproducibleExperiment[DifficultyConfig, DifficultyResult]):
    name = "basic_difficulty_sweep"
    result_type = DifficultyResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    async def execute(
        self, config: DifficultyConfig, seed: int,
    ) -> list[DifficultyResult]:
        panel = list(load_benchmark_panel(config.panel, seed=seed))
        tokenizer = load_tokenizer(config.model)
        _, parser = Inkling2().render_for_completion([])
        decode = make_tml_response_decoder(parser)
        reasoning = PolicyEvaluator(
            MessageRenderer(BOXED), tokenizer, decode,
            chat_template_kwargs={"reasoning_effort": config.reasoning_effort},
        )
        instant = PolicyEvaluator(
            MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
            lambda tokens: config.instant_prefix + tokenizer.decode(tokens, skip_special_tokens=False),
            chat_template_kwargs={"reasoning_effort": config.reasoning_effort},
        )
        def params(budget: int, stops: tuple[int, ...]) -> SamplingParams:
            return SamplingParams(budget, config.temperature, stops, seed, top_p=config.top_p, top_k=config.top_k)

        cache = RolloutCache(CACHE, config.model.model_id)
        session = nullcontext(None) if self.replay else TinkerManagedBackend.sampling(
            base_model=config.model.model_id, concurrency=config.concurrency,
        ).open()
        async with session as sampler:
            async def evaluate(group: str, problem: Problem) -> DifficultyResult:
                # Sample one full reasoning response.
                reasoning_rollout = await cache.sample(
                    sampler,
                    reasoning.prompt(problem),
                    params(config.reasoning_budget, reasoning.stop_tokens),
                )

                # Sample a separate instant answer, starting inside the answer box.
                instant_prompt = instant.prompt(problem, assistant_prefix=config.instant_prefix)
                instant_stops = (*instant.stop_tokens, instant.tokenizer.convert_tokens_to_ids("<|end_message|>"))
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
    args = parser.parse_args()
    config = DifficultyConfig()
    await BasicDifficultySweep(replay=args.replay).run(
        config, results_path("inkling"),
        seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
