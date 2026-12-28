"""Arithmetic experiment output paths."""
from pathlib import Path

OUTPUT_DIR = Path("experiment_outputs/task_difficulty/arithmetic_extension")


def calibration_path(model: str) -> Path:
    return OUTPUT_DIR / model / "calibration.jsonl"


def results_path(model: str) -> Path:
    return OUTPUT_DIR / model / "results.jsonl"
