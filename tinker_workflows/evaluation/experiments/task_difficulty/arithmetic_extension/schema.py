"""Saved natural and forced-answer measurements for arithmetic extensions."""
from pathlib import Path

from pydantic import Field

from tinker_workflows.experiments.results import ExperimentResult

OUTPUT_DIR = Path("experiment_outputs/task_difficulty/arithmetic_extension")


def calibration_path(model: str) -> Path:
    return OUTPUT_DIR / model / "calibration.jsonl"


def results_path(model: str) -> Path:
    return OUTPUT_DIR / model / "results.jsonl"


class BudgetResult(ExperimentResult):
    budget: int = Field(ge=0)
    thinking_tokens: int = Field(ge=0)
    correct: bool


class ArithmeticResult(ExperimentResult):
    group: str
    eval_index: int
    draw: int = Field(ge=0)
    operations: int = Field(ge=0)
    completion_tokens: int = Field(gt=0)
    thinking_tokens: int = Field(ge=0)
    thinking_surprisal: float = Field(ge=0, allow_inf_nan=False)
    capped: bool
    correct: bool
    probes: list[BudgetResult]
