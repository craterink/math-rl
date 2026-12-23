"""Saved source IDs and calibrated composition sizes."""
from pathlib import Path

from tinker_workflows.experiments.results import ExperimentResult

from ..compute_matching.schema import LengthSample

OUTPUT_DIR = Path("experiment_outputs/task_difficulty/composition")


def calibration_path(model: str, dataset: str, target: str = "L5") -> Path:
    return OUTPUT_DIR / model / dataset / target / "calibration.jsonl"


def results_path(model: str, dataset: str, target: str = "L5") -> Path:
    return OUTPUT_DIR / model / dataset / target / "results.jsonl"


class CompositionCalibration(ExperimentResult):
    dataset: str
    target_group: str
    target_length: float
    pilot_components: list[list[int]]
    study_components: list[list[int]]
    pilot_lengths: dict[int, float]
    study_sizes: list[int]
    samples: list[LengthSample]
