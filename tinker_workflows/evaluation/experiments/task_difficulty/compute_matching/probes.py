"""Sample natural reasoning and probe the same prefixes for all compute-matched groups."""
from __future__ import annotations

import asyncio
from math import log
from random import Random
from statistics import mean

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.experiments.task_difficulty.forced_answer import ForcedAnswerEvaluator
from tinker_workflows.evaluation.experiments.task_difficulty.reasoning import ReasoningInterruption
from tinker_workflows.evaluation.formatting import InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.training.backend import SamplingParams
from tinker_workflows.training.evaluation import PolicyEvaluator

from .natural_sampler import open_natural_sampler
from .configs import InterruptionProbeConfig
from .schema import InterruptionProbeResult, BudgetResult


async def evaluate_groups(
    config: InterruptionProbeConfig, groups: list[tuple[str, int, FreeResponseProblem]],
    seed: int, *, replay: bool = False,
) -> list[InterruptionProbeResult]:
    # Assign seeds before launching tasks and pair identical problem IDs across groups.
    rng = Random(seed)
    problem_ids = sorted({problem.eval_index for _, _, problem in groups})
    draw_seeds = {
        (index, draw): rng.getrandbits(30)
        for index in problem_ids for draw in range(config.draws)
    }
    async with open_natural_sampler(
        config.model, thinking_effort=config.thinking_effort, concurrency=config.concurrency, replay=replay,
    ) as (sampler, reasoning, stops):
        tokenizer = reasoning.tokenizer
        interruption = ReasoningInterruption.from_tokenizer(
            tokenizer, config.answer_prefix, **reasoning.chat_template_kwargs,
        )
        answer = PolicyEvaluator(MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
                                 lambda tokens: config.answer_prefix + tokenizer.decode(tokens, skip_special_tokens=False))
        answer_stops = tuple(dict.fromkeys((interruption.answer_stop_token, *stops)))

        async def evaluate(group: str, extension_size: int, problem: FreeResponseProblem, draw: int) -> InterruptionProbeResult:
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
                group=group, extension_size=extension_size, draw=draw, eval_index=problem.eval_index,
                completion_tokens=len(tokens), thinking_tokens=len(thinking), thinking_surprisal=surprisal,
                capped=rollout.stop_reason == "length", correct=reasoning.correct(problem, rollout),
                probes=[BudgetResult(budget=p.budget, thinking_tokens=p.thinking_tokens, correct=p.correct) for p in probes],
            )

        async with asyncio.TaskGroup() as tasks:
            results = [tasks.create_task(evaluate(group, extension_size, problem, draw))
                       for group, extension_size, problem in groups for draw in range(config.draws)]
        return [result.result() for result in results]
