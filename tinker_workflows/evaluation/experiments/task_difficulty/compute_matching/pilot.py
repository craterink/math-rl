"""Measure the same ordered rows at every candidate K, once per extension."""
from random import Random

from tinker_workflows.experiments.results import ExperimentResult

from .calibration import interpolate_size, pilot_medians
from .configs import SamplingConfig
from .extensions import PanelRow, ProblemExtension
from .sampling import LengthJob, sample_lengths
from .schema import LengthSample


class Pilot(ExperimentResult):
    rows: list[PanelRow]
    lengths: dict[int, float]
    samples: list[LengthSample]

    def size_for(self, target: float) -> int:
        return round(interpolate_size(target, self.lengths))


async def run_pilot(
    extension: ProblemExtension, name: str, config: SamplingConfig, seed: int, rng: Random, *, replay: bool,
) -> Pilot:
    rows = extension.build_panel(seed)
    jobs = [
        LengthJob(name, extension.extend(row, k), k, 0, rng.getrandbits(30))
        for row in rows for k in extension.pilot_sizes
    ]
    samples = await sample_lengths(config, jobs, replay=replay)
    return Pilot(rows=rows, lengths=pilot_medians(samples, extension.pilot_sizes), samples=samples)
