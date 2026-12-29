"""Match all extensions to one saved reference length."""
import argparse
import asyncio
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

from tinker_workflows.experiments.results import ExperimentResult, load_results
from tinker_workflows.experiments.stages import ExperimentStage
from tinker_workflows.model_registry import MODEL_PROFILES

from .configs import SamplingConfig
from .extensions import load_extensions
from .pilot import Pilot, run_pilot
from .references import ReferencePanel, References, reference_path


def study_directory(model: str, target: str) -> Path:
    return reference_path(model).parent / target


@dataclass(frozen=True)
class CalibrationInputs:
    config: SamplingConfig
    reference: ReferencePanel
    replay: bool = False


class CalibratedArm(ExperimentResult):
    pilot: Pilot
    k: int


class Calibration(ExperimentResult):
    seed: int
    reference: ReferencePanel
    arms: dict[str, CalibratedArm]
    study_seed: int


async def calibrate(inputs: CalibrationInputs, seed: int) -> list[Calibration]:
    # One random stream for all pilot draws and a fresh seed for the study.
    rng = Random(seed)
    arms = {}
    for name, extension in load_extensions().items():
        pilot = await run_pilot(extension, name, inputs.config, seed, rng, replay=inputs.replay)
        arms[name] = CalibratedArm(pilot=pilot, k=pilot.size_for(inputs.reference.target_length))
    return [Calibration(seed=seed, reference=inputs.reference, arms=arms, study_seed=rng.getrandbits(30))]


CALIBRATION_STAGE = ExperimentStage("extension_calibration", Calibration, calibrate)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_PROFILES, default="inkling")
    parser.add_argument("--target", choices=("L5", "HMMT"), default="L5")
    parser.add_argument("--seed", type=int, default=94)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    config = SamplingConfig(model=args.model)
    path = reference_path(config.model)
    (references,) = load_results(path, References)
    await CALIBRATION_STAGE.run(
        CalibrationInputs(config, references.panels[args.target], args.replay),
        study_directory(config.model, args.target) / "calibration.jsonl", seed=args.seed,
        configuration={**asdict(config), "reference": str(path), "target": args.target},
    )


if __name__ == "__main__":
    asyncio.run(main())
