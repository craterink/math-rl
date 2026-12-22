"""Sample natural reasoning and probe the same prefixes for all compute-matched groups."""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
from math import log
from statistics import mean

from tml_renderers import renderers

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.experiments.task_difficulty.forced_answer import ForcedAnswerEvaluator
from tinker_workflows.evaluation.experiments.task_difficulty.reasoning import ReasoningInterruption
from tinker_workflows.evaluation.formatting import BOXED, InstantBoxedAnswerFormatter
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.experiments.rollouts import CachedSampler, RolloutCache
from tinker_workflows.training.backend import SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from ..basic_difficulty_sweep.schema import CACHE
from .sampling import sample_completion
from .configs import ProbeConfig
from .schema import ComputeResult, BudgetResult


async def evaluate_groups(
    config: ProbeConfig, groups: list[tuple[str, int, FreeResponseProblem]],
    seed: int, *, replay: bool = False,
) -> list[ComputeResult]:
    profile = MODEL_PROFILES[config.model]
    tokenizer = load_tokenizer(profile)
    renderer = getattr(renderers, profile.renderer_name)()
    _, parser = renderer.render_for_completion([])
    options = profile.thinking_kwargs(thinking=True, effort=config.thinking_effort)
    reasoning = PolicyEvaluator(MessageRenderer(BOXED), tokenizer, make_tml_response_decoder(parser),
                                chat_template_kwargs=options)
    interruption = ReasoningInterruption.from_tokenizer(
        tokenizer, config.answer_prefix, **options,
    )
    answer = PolicyEvaluator(MessageRenderer(InstantBoxedAnswerFormatter()), tokenizer,
                             lambda tokens: config.answer_prefix + tokenizer.decode(tokens, skip_special_tokens=False))
    stops = tuple(dict.fromkeys((*reasoning.stop_tokens, *renderer.stop())))
    answer_stops = tuple(dict.fromkeys((interruption.answer_stop_token, *stops)))
    cache = RolloutCache(CACHE, profile.model_id)
    session = nullcontext(None) if replay else TinkerManagedBackend.sampling(
        base_model=profile.model_id, concurrency=config.concurrency,
    ).open()
    async with session as backend:
        sampler = CachedSampler(cache, backend)
        async def evaluate(group: str, extension_size: int, problem: FreeResponseProblem, draw: int) -> ComputeResult:
            # Match the historical per-question and per-draw seed schedule.
            draw_seed = seed + problem.eval_index + 10000 * draw
            prompt = reasoning.prompt(problem)
            rollout = await sample_completion(
                sampler, prompt, budget=config.reasoning_budget, block_size=config.block_size,
                temperature=config.temperature, stop_tokens=stops, seed=draw_seed,
            )
            tokens, logprobs = rollout.tokens, rollout.logprobs
            thinking = interruption.extract_thinking_tokens(tokens)
            start = len(interruption.thinking_header)
            thinking_logprobs = logprobs[start:start + len(thinking)]
            surprisal = -mean(thinking_logprobs) / log(2) if thinking_logprobs else 0.0
            # Probe the same natural thinking prefix at every cutoff, including zero.
            forced = ForcedAnswerEvaluator(interruption, answer, SamplingParams(
                config.answer_budget, config.temperature, answer_stops,
                draw_seed + 500000,
            ))
            probes = await forced.evaluate(sampler, problem, prompt, thinking, config.budgets)
            return ComputeResult(
                group=group, extension_size=extension_size, draw=draw, eval_index=problem.eval_index,
                completion_tokens=len(tokens), thinking_tokens=len(thinking), thinking_surprisal=surprisal,
                capped=rollout.stop_reason == "length", correct=reasoning.correct(problem, rollout),
                probes=[BudgetResult(budget=p.budget, thinking_tokens=p.thinking_tokens, correct=p.correct) for p in probes],
            )

        async with asyncio.TaskGroup() as tasks:
            results = [tasks.create_task(evaluate(group, extension_size, problem, draw))
                       for group, extension_size, problem in groups for draw in range(config.draws)]
        return [result.result() for result in results]
