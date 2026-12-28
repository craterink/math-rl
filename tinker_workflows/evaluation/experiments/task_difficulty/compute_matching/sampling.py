"""Sample natural completions for compute calibration."""
import asyncio
from dataclasses import dataclass

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.training.backend import SamplingParams

from .configs import SamplingConfig
from .natural_sampler import open_natural_sampler
from .schema import LengthSample


@dataclass(frozen=True)
class LengthJob:
    group: str
    problem: FreeResponseProblem
    extension_size: int
    draw: int
    seed: int


async def sample_lengths(config: SamplingConfig, jobs: list[LengthJob], *, replay: bool = False) -> list[LengthSample]:
    """Measure calibration jobs with the same model, renderer and cache as the probe runs."""
    async with open_natural_sampler(
        config.model, thinking_effort=config.thinking_effort, concurrency=config.concurrency, replay=replay,
    ) as (sampler, evaluator, stops):
        async def measure(job: LengthJob) -> LengthSample:
            rollout = await sampler.sample_one(
                evaluator.prompt(job.problem),
                SamplingParams(config.reasoning_budget, config.temperature, stops, job.seed),
            )
            return LengthSample(
                group=job.group, eval_index=job.problem.eval_index, draw=job.draw,
                extension_size=job.extension_size, completion_tokens=len(rollout.tokens),
                correct=evaluator.correct(job.problem, rollout), capped=rollout.stop_reason == "length",
            )

        async with asyncio.TaskGroup() as tasks:
            measurements = [tasks.create_task(measure(job)) for job in jobs]
        return [measurement.result() for measurement in measurements]
