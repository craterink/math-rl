"""Open the sampler and evaluator for natural boxed math completions."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext

from tml_renderers import renderers

from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.experiments.rollouts import CachedSampler, RolloutCache
from tinker_workflows.model_registry import MODEL_PROFILES, ThinkingEffort
from tinker_workflows.training.backend import TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from ..basic_difficulty_sweep.schema import CACHE


@asynccontextmanager
async def open_natural_sampler(
    model: str, *, thinking_effort: ThinkingEffort, concurrency: int, replay: bool = False,
) -> AsyncIterator[tuple[CachedSampler, PolicyEvaluator, tuple[int, ...]]]:
    """Use the same rendering, grading, and stop policy for calibration and probing."""
    profile = MODEL_PROFILES[model]
    tokenizer = load_tokenizer(profile)
    renderer = getattr(renderers, profile.renderer_name)()
    _, parser = renderer.render_for_completion([])
    evaluator = PolicyEvaluator(
        MessageRenderer(BOXED), tokenizer, make_tml_response_decoder(parser),
        chat_template_kwargs=profile.thinking_kwargs(thinking=True, effort=thinking_effort),
    )
    stops = tuple(dict.fromkeys((*evaluator.stop_tokens, *renderer.stop())))
    cache = RolloutCache(CACHE, profile.model_id)
    session = nullcontext(None) if replay else TinkerManagedBackend.sampling(
        base_model=profile.model_id, concurrency=concurrency,
    ).open()
    async with session as backend:
        yield CachedSampler(cache, backend), evaluator, stops
