"""Common measurement records for compute-matched experiments."""
from pydantic import AliasChoices, Field

from tinker_workflows.experiments.results import ExperimentResult


class LengthSample(ExperimentResult):
    group: str
    eval_index: int
    draw: int
    # Zero for an unmodified problem.
    extension_size: int = Field(ge=0, validation_alias=AliasChoices("extension_size", "operations"))
    completion_tokens: int
    correct: bool
    capped: bool
