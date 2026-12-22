"""Sample bounded natural completions in deterministic continuation blocks."""
import asyncio
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass

from tml_renderers import renderers

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.experiments.rollouts import CachedSampler, RolloutCache
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.backend import Rollout, SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from ..basic_difficulty_sweep.schema import CACHE
from .configs import SamplingConfig
from .schema import LengthSample


async def sample_completion(
    sampler: CachedSampler, prompt: list[int],
    *, budget: int, block_size: int, temperature: float, stop_tokens: tuple[int, ...], seed: int,
) -> Rollout:
    """Sample in the original experiment's continuation blocks."""
    tokens: list[int] = []
    logprobs: list[float] = []
    for block, offset in enumerate(range(0, budget, block_size)):
        rollout = await sampler.sample_one(
            prompt + tokens, SamplingParams(min(block_size, budget - offset), temperature,
                                           stop_tokens, seed + 1_000_000 * block),
        )
        tokens.extend(rollout.tokens)
        logprobs.extend(rollout.logprobs)
        if rollout.stop_reason != "length":
            break
    return Rollout(tokens, logprobs, rollout.stop_reason)


@dataclass(frozen=True)
class LengthJob:
    group: str
    problem: FreeResponseProblem
    extension_size: int
    draw: int
    seed: int


@asynccontextmanager
async def open_natural_sampler(config: SamplingConfig, *, replay: bool = False):
    """Use identical rendering, stop policy and cached sampling at both stages."""
    profile = MODEL_PROFILES[config.model]
    tokenizer = load_tokenizer(profile)
    renderer = getattr(renderers, profile.renderer_name)()
    _, parser = renderer.render_for_completion([])
    evaluator = PolicyEvaluator(
        MessageRenderer(BOXED), tokenizer, make_tml_response_decoder(parser),
        chat_template_kwargs=profile.thinking_kwargs(thinking=True, effort=config.thinking_effort),
    )
    stops = tuple(dict.fromkeys((*evaluator.stop_tokens, *renderer.stop())))
    cache = RolloutCache(CACHE, profile.model_id)
    session = nullcontext(None) if replay else TinkerManagedBackend.sampling(
        base_model=profile.model_id, concurrency=config.concurrency,
    ).open()
    async with session as backend:
        yield CachedSampler(cache, backend), evaluator, stops


async def sample_lengths(config: SamplingConfig, jobs: list[LengthJob], *, replay: bool = False) -> list[LengthSample]:
    """Measure calibration jobs with the same model, renderer and cache as the probe runs."""
    async with open_natural_sampler(config, replay=replay) as (sampler, evaluator, stops):
        async def measure(job: LengthJob) -> LengthSample:
            rollout = await sample_completion(
                sampler, evaluator.prompt(job.problem), budget=config.reasoning_budget,
                block_size=config.block_size, temperature=config.temperature,
                stop_tokens=stops, seed=job.seed,
            )
            return LengthSample(
                group=job.group, eval_index=job.problem.eval_index, draw=job.draw,
                extension_size=job.extension_size, completion_tokens=len(rollout.tokens),
                correct=evaluator.correct(job.problem, rollout), capped=rollout.stop_reason == "length",
            )

        async with asyncio.TaskGroup() as tasks:
            measurements = [tasks.create_task(measure(job)) for job in jobs]
        return [measurement.result() for measurement in measurements]
