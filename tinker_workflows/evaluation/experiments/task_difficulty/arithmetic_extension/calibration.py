"""Calibration settings and records for length-matched arithmetic comparisons."""

import argparse
import asyncio
from collections import defaultdict
from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

from tml_renderers import renderers

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.selection import BenchmarkSelection, load_benchmark_panel
from tinker_workflows.evaluation.decoding import make_tml_response_decoder
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.evaluation.tokenizers import load_tokenizer
from tinker_workflows.experiments.results import ExperimentResult, load_results
from tinker_workflows.experiments.rollouts import CachedSampler, RolloutCache
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES, ThinkingEffort
from tinker_workflows.training.backend import Rollout, SamplingParams, TinkerManagedBackend
from tinker_workflows.training.evaluation import PolicyEvaluator

from ..basic_difficulty_sweep.schema import CACHE, DifficultyResult, results_path
from ..panel import DEFAULT_PANEL
from .problems import extend_arithmetic
from .schema import calibration_path


@dataclass(frozen=True)
class CalibrationConfig:
    model: str = "inkling"
    thinking_effort: ThinkingEffort = "low"
    temperature: float = 1.0
    seed: int = 94
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
    # The original pilot used this fixed panel of integer-answer L1 questions.
    l1_ids: tuple[int, ...] = (404, 79, 172, 187, 374, 262, 449, 457, 387, 474, 148, 447)
    panel_size: int = 12
    operation_counts: tuple[int, ...] = (6, 20, 48, 120, 180, 240)
    reasoning_budget: int = 8192
    block_size: int = 4096
    repeat_seed: int = 20261220
    pilot_seed: int = 4020000
    concurrency: int = 32


@dataclass(frozen=True)
class CalibrationInputs:
    config: CalibrationConfig
    baseline: Sequence[DifficultyResult]
    replay: bool = False


class LengthSample(ExperimentResult):
    group: str
    eval_index: int
    draw: int
    operations: int
    completion_tokens: int
    correct: bool
    capped: bool


class CalibrationResult(ExperimentResult):
    l1_ids: list[int]
    l5_ids: list[int]
    hmmt_ids: list[int]
    short_operations: int
    long_operations: int
    l5_target: float
    hmmt_target: float
    pilot_lengths: dict[int, float]
    samples: list[LengthSample]


def select_panel(samples: list[LengthSample], group: str, size: int) -> tuple[list[int], float]:
    """Choose length quantiles among problems with two correct, uncapped draws."""
    lengths: dict[int, list[int]] = defaultdict(list)
    for sample in samples:
        if sample.group == group and sample.correct and not sample.capped:
            lengths[sample.eval_index].append(sample.completion_tokens)
    eligible = sorted((median(values), index) for index, values in lengths.items() if len(values) >= 2)
    if len(eligible) < size:
        raise ValueError(f"Need {size} eligible {group} problems, found {len(eligible)}.")
    selected = [eligible[int((position + 0.5) * len(eligible) / size)] for position in range(size)]
    return [index for _, index in selected], float(median(length for length, _ in selected))


def interpolate_operations(target: float, pilot_lengths: dict[int, float]) -> int:
    """Interpolate the operation count between observed pilot medians."""
    points = sorted((length, operations) for operations, length in pilot_lengths.items())
    for (low, left), (high, right) in zip(points, points[1:]):
        if low <= target <= high and high > low:
            return round(left + (right - left) * (target - low) / (high - low))
    raise ValueError(f"Target length {target} is outside the pilot range; extend operation_counts.")


def calibrate(config: CalibrationConfig, samples: list[LengthSample]) -> CalibrationResult:
    l5_ids, l5_target = select_panel(samples, "L5", config.panel_size)
    hmmt_ids, hmmt_target = select_panel(samples, "HMMT", config.panel_size)
    pilot_lengths = {
        operations: float(median(
            sample.completion_tokens for sample in samples
            if sample.operations == operations and sample.correct and not sample.capped
        ))
        for operations in config.operation_counts
    }
    return CalibrationResult(
        l1_ids=list(config.l1_ids), l5_ids=l5_ids, hmmt_ids=hmmt_ids,
        short_operations=interpolate_operations(l5_target, pilot_lengths),
        long_operations=interpolate_operations(hmmt_target, pilot_lengths),
        l5_target=l5_target, hmmt_target=hmmt_target, pilot_lengths=pilot_lengths, samples=samples,
    )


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


async def execute_calibration(inputs: CalibrationInputs, seed: int) -> list[CalibrationResult]:
    config = inputs.config
    panel = {
        problem.eval_index: (group, problem)
        for group, problem in load_benchmark_panel(config.panel, seed=seed)
        if isinstance(problem, FreeResponseProblem)
    }
    samples = [
        LengthSample(group=row.group, eval_index=row.eval_index, draw=0, operations=0,
                     completion_tokens=row.completion_tokens, correct=row.final_correct, capped=row.capped)
        for row in inputs.baseline if row.group in ("L5", "HMMT")
    ]
    candidate_ids = {index for index, (group, _) in panel.items() if group in ("L5", "HMMT")}
    if {sample.eval_index for sample in samples} != candidate_ids or len(samples) != len(candidate_ids):
        raise ValueError("Run the paired difficulty experiment on the configured panel before calibration.")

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
    session = nullcontext(None) if inputs.replay else TinkerManagedBackend.sampling(
        base_model=profile.model_id, concurrency=config.concurrency,
    ).open()
    async with session as backend:
        sampler = CachedSampler(cache, backend)
        async def measure(index: int, draw: int, operations: int, draw_seed: int) -> LengthSample:
            group, problem = panel[index]
            problem = extend_arithmetic(problem, operations)
            rollout = await sample_completion(
                sampler, evaluator.prompt(problem), budget=config.reasoning_budget,
                block_size=config.block_size, temperature=config.temperature,
                stop_tokens=stops, seed=draw_seed,
            )
            return LengthSample(
                group=group, eval_index=index, draw=draw, operations=operations,
                completion_tokens=len(rollout.tokens), correct=evaluator.correct(problem, rollout),
                capped=rollout.stop_reason == "length",
            )

        async with asyncio.TaskGroup() as tasks:
            repeats = [
                tasks.create_task(measure(index, draw, 0, config.repeat_seed + index + 10_000 * draw))
                for index in sorted(candidate_ids) for draw in (1, 2)
            ]
            pilots = [
                tasks.create_task(measure(index, 0, operations, config.pilot_seed + index))
                for index in config.l1_ids for operations in config.operation_counts
            ]
    samples.extend(task.result() for task in repeats + pilots)
    return [calibrate(config, samples)]


CALIBRATION_STAGE = ExperimentStage(
    "arithmetic_calibration", CalibrationResult, execute_calibration,
)

async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--baseline", type=Path, help="Path to the scored basic difficulty sweep")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = CalibrationConfig(model=args.model)
    baseline = args.baseline or results_path(config.model)
    inputs = CalibrationInputs(config, load_results(baseline, DifficultyResult), replay=args.replay)
    await CALIBRATION_STAGE.run(
        inputs, calibration_path(config.model), seed=config.seed,
        configuration={**asdict(config), "baseline": str(baseline)},
    )


if __name__ == "__main__":
    asyncio.run(main())
