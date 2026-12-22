"""Typed results of the paired reasoning-budget experiment."""

from pathlib import Path

from pydantic import Field

from tinker_workflows.experiments.results import ExperimentResult

ROOT = Path("experiment_outputs/task_difficulty")
LEGACY = ROOT / "inkling_difficulty"
OUTPUT = ROOT / "basic_difficulty_sweep" / "results.jsonl"
# Continue using existing downloads and archived results after the rename.
if not OUTPUT.parent.exists() and LEGACY.exists():
    OUTPUT = LEGACY / OUTPUT.name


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
