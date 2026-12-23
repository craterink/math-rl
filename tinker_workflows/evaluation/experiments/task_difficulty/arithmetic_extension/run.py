"""Compare answer recoverability for natural problems and extended L1 problems."""
import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path

from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.experiments.results import load_results
from tinker_workflows.model_registry import MODEL_PROFILES

from ..compute_matching.probes import evaluate_groups
from ..compute_matching.schema import ComputeResult
from .calibration import CalibrationResult
from .configs import ArithmeticConfig, load_groups
from .schema import calibration_path, results_path


class ArithmeticExtension(ReproducibleExperiment[ArithmeticConfig, ComputeResult]):
    name = "arithmetic_extension"
    result_type = ComputeResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    @classmethod
    def generate_artifacts(cls, results: list[ComputeResult], output_dir: Path) -> None:
        from .plot import plot

        plot(results, output_dir)

    async def execute(self, config: ArithmeticConfig, seed: int) -> list[ComputeResult]:
        return await evaluate_groups(config, load_groups(config), seed, replay=self.replay)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    (calibration,) = load_results(calibration_path(args.model), CalibrationResult)
    config = ArithmeticConfig(
        model=args.model,
        l1_ids=tuple(calibration.l1_ids), l5_ids=tuple(calibration.l5_ids), hmmt_ids=tuple(calibration.hmmt_ids),
        short_operations=calibration.short_operations, long_operations=calibration.long_operations,
    )
    await ArithmeticExtension(replay=args.replay).run(
        config, results_path(config.model), seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
