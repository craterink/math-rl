"""Compare answer recoverability for natural problems and extended L1 problems."""
import argparse
import asyncio
from dataclasses import asdict
from pathlib import Path

from tinker_workflows.experiments.experiment import Prequels, ReproducibleExperiment
from tinker_workflows.model_registry import MODEL_PROFILES

from ..compute_matching.configs import InterruptionProbeConfig
from ..compute_matching.probes import evaluate_groups
from ..compute_matching.schema import InterruptionProbeResult
from .calibration import CALIBRATION_STAGE
from .configs import ArithmeticInputs, build_arithmetic_probe_groups
from .schema import calibration_path, results_path


class ArithmeticExtension(ReproducibleExperiment[InterruptionProbeConfig, InterruptionProbeResult, ArithmeticInputs]):
    name = "arithmetic_extension"
    result_type = InterruptionProbeResult

    def __init__(self, *, replay: bool = False):
        self.replay = replay

    def load_prequels(self, config: InterruptionProbeConfig, prequels: Prequels) -> ArithmeticInputs:
        (calibration,) = prequels.load(CALIBRATION_STAGE, calibration_path(config.model))
        return ArithmeticInputs(config, calibration)

    @classmethod
    def generate_artifacts(cls, results: list[InterruptionProbeResult], output_dir: Path) -> None:
        from .plot import plot

        plot(results, output_dir)

    async def execute(self, inputs: ArithmeticInputs, seed: int) -> list[InterruptionProbeResult]:
        config = inputs.config
        return await evaluate_groups(config, build_arithmetic_probe_groups(inputs.calibration), seed, replay=self.replay)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = InterruptionProbeConfig(model=args.model)
    await ArithmeticExtension(replay=args.replay).run(
        config, results_path(config.model), seed=config.seed, configuration=asdict(config),
    )


if __name__ == "__main__":
    asyncio.run(main())
