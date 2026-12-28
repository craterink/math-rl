"""Select natural L5 and HMMT reference panels once per model."""
import argparse
import asyncio
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.selection import BenchmarkSelection, load_benchmark_panel
from tinker_workflows.experiments.results import ExperimentResult
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES

from ..panel import DEFAULT_PANEL
from .calibration import select_panel
from .configs import SamplingConfig
from .sampling import LengthJob, sample_lengths
from .schema import LengthSample


def reference_path(model: str) -> Path:
    return Path("experiment_outputs/task_difficulty/compute_matching") / model / "references.jsonl"


@dataclass(frozen=True, kw_only=True)
class ReferenceConfig(SamplingConfig):
    seed: int = 94
    panel_size: int = 12
    panel: tuple[BenchmarkSelection, ...] = DEFAULT_PANEL
    replay: bool = False


class ReferencePanel(ExperimentResult):
    group: str
    ids: list[int]
    target_length: float


class References(ExperimentResult):
    panels: dict[str, ReferencePanel]
    samples: list[LengthSample]


def select_references(samples: list[LengthSample], size: int) -> References:
    panels = {}
    for group in ("L5", "HMMT"):
        ids, target = select_panel(samples, group, size)
        panels[group] = ReferencePanel(group=group, ids=ids, target_length=target)
    return References(panels=panels, samples=samples)


async def measure_references(config: ReferenceConfig, seed: int) -> list[References]:
    # Use the original panel order so seeded subsampling selects the same L5 candidates.
    candidates = {
        problem.eval_index: (group, problem)
        for group, problem in load_benchmark_panel(config.panel, seed=seed)
        if group in ("L5", "HMMT") and isinstance(problem, FreeResponseProblem)
    }
    rng = Random(seed)
    jobs = [
        LengthJob(group, problem, extension_size=0, draw=draw, seed=rng.getrandbits(30))
        for _, (group, problem) in sorted(candidates.items()) for draw in range(3)
    ]
    samples = await sample_lengths(config, jobs, replay=config.replay)
    return [select_references(samples, config.panel_size)]


REFERENCE_STAGE = ExperimentStage("reference_panels", References, measure_references)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = ReferenceConfig(model=args.model, replay=args.replay)
    await REFERENCE_STAGE.run(config, reference_path(config.model), seed=config.seed, configuration=asdict(config))


if __name__ == "__main__":
    asyncio.run(main())
