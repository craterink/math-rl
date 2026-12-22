"""Segment a thinking trajectory so perturbations share the same initial tokens."""

from dataclasses import dataclass

from tinker_workflows.experiments.rollouts import RolloutCache
from tinker_workflows.training.backend import FixedPolicySampler, SamplingParams


@dataclass(frozen=True)
class ThinkingPrefix:
    tokens: tuple[int, ...] = ()
    generated: int = 0
    ended: bool = False


async def continue_thinking(
    cache: RolloutCache, sampler: FixedPolicySampler | None, prompt: list[int],
    prefix: ThinkingPrefix, budget: int, stops: tuple[int, ...], seed: int,
    *, temperature: float = 1.0, insert: tuple[int, ...] = (),
) -> ThinkingPrefix:
    if prefix.ended or budget <= prefix.generated:
        return prefix
    remaining = budget - prefix.generated
    rollout = await cache.sample(
        sampler, [*prompt, *prefix.tokens, *insert],
        SamplingParams(remaining, temperature, stops, seed),
    )
    end = next((i for i, token in enumerate(rollout.tokens) if token in stops), len(rollout.tokens))
    tokens = rollout.tokens[:end]
    return ThinkingPrefix(
        (*prefix.tokens, *insert, *tokens), prefix.generated + len(tokens),
        end < len(rollout.tokens) or len(tokens) < remaining or rollout.stop_reason == "stop",
    )
