"""Per-question results from silent reasoning cutoffs."""

from pathlib import Path

from pydantic import Field

from tinker_workflows.experiments.results import ExperimentResult

OUTPUT = Path("experiment_outputs/task_difficulty/inkling_difficulty/interrupt_answer/results.jsonl")


class InterruptAnswerResult(ExperimentResult):
    eval_index: int
    group: str
    budget: int = Field(ge=0)
    thinking_tokens: int = Field(ge=0)
    correct: bool
