"""Sampling protocol shared by the temperature sweep and its length calibration."""

from tml_renderers import renderers

from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.observations import Rollout
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.experiments.rollouts import RolloutCache
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.backend import FixedPolicySampler, SamplingParams
from tinker_workflows.training.evaluation import PolicyEvaluator

from .configs import TemperatureConfig


def make_evaluator(config: TemperatureConfig) -> PolicyEvaluator:
    profile = MODEL_PROFILES[config.model]
    tokenizer = load_tokenizer(profile)
    renderer = getattr(renderers, profile.renderer_name)()
    _, parser = renderer.render_for_completion([])
    return PolicyEvaluator(
        MessageRenderer(BOXED), tokenizer, make_tml_response_decoder(parser),
        chat_template_kwargs=profile.thinking_kwargs(thinking=True, effort=config.thinking_effort),
    )


async def sample_completion(
    sampler: FixedPolicySampler | None, cache: RolloutCache, prompt: list[int],
    *, config: TemperatureConfig, temperature: float, stop_tokens: tuple[int, ...], seed: int,
) -> Rollout:
    """Continue capped blocks using the historical paired seed schedule."""
    tokens: list[int] = []
    logprobs: list[float] = []
    stop_reason = "length"
    for block, offset in enumerate(range(0, config.reasoning_budget, config.block_size)):
        parameters = SamplingParams(
            min(config.block_size, config.reasoning_budget - offset),
            temperature, stop_tokens, seed + 1_000_000 * block,
        )
        rollout = await cache.sample(sampler, prompt + tokens, parameters)
        tokens.extend(rollout.tokens)
        logprobs.extend(rollout.logprobs)
        stop_reason = rollout.stop_reason
        if stop_reason != "length":
            break
    return Rollout(tokens, logprobs, stop_reason)
