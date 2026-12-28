"""Common measurement records for compute-matched experiments."""
from pydantic import AliasChoices, Field

from tinker_workflows.experiments.results import ExperimentResult


class BudgetResult(ExperimentResult):
    budget: int = Field(ge=0)
    thinking_tokens: int = Field(ge=0)
    correct: bool


class InterruptionProbeResult(ExperimentResult):
    group: str
    eval_index: int
    draw: int = Field(ge=0)
    extension_size: int = Field(ge=0, validation_alias=AliasChoices("extension_size", "operations"))
    completion_tokens: int = Field(gt=0)
    thinking_tokens: int = Field(ge=0)
    thinking_surprisal: float = Field(ge=0, allow_inf_nan=False)
    capped: bool
    correct: bool
    probes: list[BudgetResult]


class LengthSample(ExperimentResult):
    group: str
    eval_index: int
    draw: int
    # Zero for an unmodified problem.
    extension_size: int = Field(ge=0, validation_alias=AliasChoices("extension_size", "operations"))
    completion_tokens: int
    correct: bool
    capped: bool
