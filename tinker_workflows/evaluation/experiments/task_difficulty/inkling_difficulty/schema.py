"""Typed results of the paired Inkling reasoning-budget experiment."""

from pathlib import Path

from pydantic import Field

from tinker_workflows.experiments.results import ExperimentResult

OUTPUT = Path("experiment_outputs/task_difficulty/inkling_difficulty/results.jsonl")


class DifficultyResult(ExperimentResult):
    eval_index: int
    group: str
    total_logprob: float = Field(allow_inf_nan=False)
    completion_tokens: int = Field(gt=0)
    first_correct_token: int | None
    capped: bool
    final_correct: bool
    instant_correct: bool


def results_path(name: str) -> Path:
    return OUTPUT if name == "inkling" else OUTPUT.parent / name / OUTPUT.name
