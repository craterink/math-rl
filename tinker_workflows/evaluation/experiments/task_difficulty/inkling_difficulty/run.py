"""Compare reasoning and instant-answer performance across math difficulty levels."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

from transformers import AutoTokenizer
from tml_renderers.renderers import Inkling2

from tinker_workflows.data.problem import Problem
from tinker_workflows.data.selection import BenchmarkSelection, load_benchmark_panel
from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.observations import first_correct_token
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.tinker_models import INKLING_2_MINI_FREE, ModelConfiguration
from tinker_workflows.training.backend import SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from .schema import DifficultyResult, OUTPUT

@dataclass(frozen=True)
class DifficultyConfig:
    model: ModelConfiguration = INKLING_2_MINI_FREE
    reasoning_budget: int = 8_192
    instant_budget: int = 128
    temperature: float = 1.0
    reasoning_effort: str = "minimal"
    instant_prefix: str = r"\boxed{"
    seed: int = 94
    concurrency: int = 12
    panel: tuple[BenchmarkSelection, ...] = (
        *(BenchmarkSelection("math500", f"L{level}", level=level, sample_size=25) for level in range(1, 6)),
        BenchmarkSelection("aime2026", "AIME", index_offset=6000),
        BenchmarkSelection("hmmt_feb2026", "HMMT", index_offset=7000),
    )


class InklingDifficulty(ReproducibleExperiment[DifficultyConfig, DifficultyResult]):
    name = "inkling_difficulty"
    result_type = DifficultyResult

    async def execute(
        self, config: DifficultyConfig, seed: int,
    ) -> list[DifficultyResult]:
        panel = list(load_benchmark_panel(config.panel, seed=seed))
        tokenizer = AutoTokenizer.from_pretrained(config.model.tokenizer_id, revision=config.model.tokenizer_revision)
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
        async with TinkerManagedBackend.sampling(base_model=config.model.model_id, concurrency=config.concurrency).open() as sampler:
            async def evaluate(group: str, problem: Problem) -> DifficultyResult:
                # Sample one full reasoning response.
                reasoning_rollout = await sampler.sample_one(
                    reasoning.prompt(problem),
                    SamplingParams(config.reasoning_budget, config.temperature, reasoning.stop_tokens, seed),
                )

                # Sample a separate instant answer, starting inside the answer box.
                instant_prompt = instant.prompt(problem, assistant_prefix=config.instant_prefix)
                instant_stops = (*instant.stop_tokens, instant.tokenizer.convert_tokens_to_ids("<|end_message|>"))
                instant_rollout = await sampler.sample_one(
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
    config = DifficultyConfig()
    await InklingDifficulty().run(
        config, OUTPUT,
        seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
