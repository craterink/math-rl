"""Paired results with one row per model, question, seed and condition."""

from pathlib import Path

from pydantic import Field

from tinker_workflows.experiments.results import ExperimentResult

OUTPUT_DIR = Path("experiment_outputs/task_difficulty/perturbations")


class PerturbationResult(ExperimentResult):
    model: str
    eval_index: int
    draw: int = Field(ge=0)
    arm: str
    correct: bool
    thinking_tokens: int = Field(ge=0)
    inserted_tokens: int = Field(ge=0)
    exposed: bool
