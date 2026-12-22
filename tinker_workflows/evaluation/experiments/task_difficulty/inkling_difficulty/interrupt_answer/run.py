"""Probe Inkling's answer accuracy after silently interrupting its reasoning."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from pathlib import Path

from transformers import AutoTokenizer

from tinker_workflows.data.problem import Problem
from tinker_workflows.data.selection import load_benchmark_panel
from tinker_workflows.evaluation.experiments.task_difficulty.forced_answer import ForcedAnswerEvaluator
from tinker_workflows.evaluation.experiments.task_difficulty.reasoning import ReasoningInterruption
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.training.backend import SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator, encode_chat

from ..configs import InklingExperimentConfig
from .schema import InterruptAnswerResult, OUTPUT


@dataclass(frozen=True)
class InterruptAnswerConfig(InklingExperimentConfig):
    thinking_budgets: tuple[int, ...] = (0, 128, 256, 512, 1_024)


class InklingInterruptAnswer(ReproducibleExperiment[InterruptAnswerConfig, InterruptAnswerResult]):
    name = "inkling_interrupt_answer"
    result_type = InterruptAnswerResult

    async def execute(self, config: InterruptAnswerConfig, seed: int) -> list[InterruptAnswerResult]:
        panel = list(load_benchmark_panel(config.panel, seed=seed))
        tokenizer = AutoTokenizer.from_pretrained(config.model.tokenizer_id, revision=config.model.tokenizer_revision)
        interruption = ReasoningInterruption.from_tokenizer(
            tokenizer, config.instant_prefix, reasoning_effort=config.reasoning_effort,
        )
        reasoning_renderer = MessageRenderer(BOXED)
        answer = PolicyEvaluator(
            MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
            lambda tokens: config.instant_prefix + tokenizer.decode(tokens, skip_special_tokens=False),
            chat_template_kwargs={"reasoning_effort": config.reasoning_effort},
        )
        thinking_stops = (*answer.stop_tokens, interruption.thinking_stop_token)
        answer_stops = (*answer.stop_tokens, interruption.answer_stop_token)
        reasoning_params = SamplingParams(
            max(config.thinking_budgets) + len(interruption.thinking_header), config.temperature, thinking_stops, seed,
        )
        probe = ForcedAnswerEvaluator(
            interruption, answer, SamplingParams(config.instant_budget, config.temperature, answer_stops, seed),
        )

        async with TinkerManagedBackend.sampling(base_model=config.model.model_id, concurrency=config.concurrency).open() as sampler:
            async def evaluate(group: str, problem: Problem) -> list[InterruptAnswerResult]:
                # Sample one thinking trajectory, stopping at its natural end or the longest cutoff.
                prompt = encode_chat(
                    tokenizer, reasoning_renderer.render(problem), add_generation_prompt=True,
                    continue_final_message=False, reasoning_effort=config.reasoning_effort,
                )
                rollout = await sampler.sample_one(prompt, reasoning_params)
                thinking = interruption.extract_thinking_tokens(rollout.tokens)

                # Force a visible answer at each cutoff in that same reasoning trajectory.
                observations = await probe.evaluate(
                    sampler, problem, prompt, thinking, config.thinking_budgets,
                    instant_prompt=answer.prompt(problem, assistant_prefix=config.instant_prefix),
                )
                return [
                    InterruptAnswerResult(
                        eval_index=problem.eval_index, group=group, budget=observation.budget,
                        thinking_tokens=observation.thinking_tokens, correct=observation.correct,
                    )
                    for observation in observations
                ]

            async with asyncio.TaskGroup() as tasks:
                evaluations = [tasks.create_task(evaluate(group, problem)) for group, problem in panel]
            return [row for evaluation in evaluations for row in evaluation.result()]


    @classmethod
    def generate_artifacts(cls, results: list[InterruptAnswerResult], output_dir: Path) -> None:
        from .plot import plot

        plot(results, output_dir)


async def main() -> None:
    config = InterruptAnswerConfig()
    await InklingInterruptAnswer().run(config, OUTPUT, seed=config.seed, configuration=asdict(config))


if __name__ == "__main__":
    asyncio.run(main())
