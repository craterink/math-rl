"""Typed results of the paired reasoning-budget experiment."""

from pathlib import Path

from pydantic import Field

from tinker_workflows.experiments.results import ExperimentResult

ROOT = Path("experiment_outputs/task_difficulty")
LEGACY = ROOT / "inkling_difficulty"
OUTPUT_DIR = ROOT / "basic_difficulty_sweep"
CACHE = Path("experiment_outputs/rollouts.sqlite3")


class DifficultyResult(ExperimentResult):
    eval_index: int
    group: str
    total_logprob: float = Field(allow_inf_nan=False)
    completion_tokens: int = Field(gt=0)
    first_correct_token: int | None
    capped: bool
    final_correct: bool
    instant_correct: bool


def results_path(name: str, output_dir: Path = OUTPUT_DIR) -> Path:
    return output_dir / name / "results.jsonl"
