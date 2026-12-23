"""Typed per-draw temperature sweep measurements."""

from pathlib import Path

from pydantic import Field

from tinker_workflows.experiments.results import ExperimentResult

ROOT = Path("experiment_outputs/task_difficulty/temperature_divergence")
CACHE = Path("experiment_outputs/rollouts.sqlite3")


def results_path(model: str) -> Path:
    return ROOT / model / "results.jsonl"


class TemperatureResult(ExperimentResult):
    eval_index: int
    group: str
    temperature: float
    completion_tokens: int = Field(gt=0)
    capped: bool
    has_answer: bool
    correct: bool
    correct_at_4096: bool
    script_drift_token: int | None
    repetition_token: int | None
    foreign_letter_ratios: list[float]
    # Held-out T=1 reference trace; the other temperatures are used only for divergence/accuracy.
    thinking_surprisal: float | None = None

    def diverged_by(self, token_limit: int | None = None) -> bool:
        return any(
            token is not None and (token_limit is None or token <= token_limit)
            for token in (self.script_drift_token, self.repetition_token)
        )
