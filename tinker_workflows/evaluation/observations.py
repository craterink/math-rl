"""Observed properties of a single sampled response."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import TYPE_CHECKING, TypeAlias

from tinker_workflows.data.problem import Problem

if TYPE_CHECKING:
    from tinker_workflows.evaluation.rendering import MessageRenderer

MeasurementValue: TypeAlias = int | float | bool | str | None


@dataclass(frozen=True)
class Rollout:
    tokens: list[int]
    logprobs: list[float]
    stop_reason: str
    sequence_id: str | None = None


@dataclass(frozen=True)
class ResponseObservation:
    problem: Problem
    rollout: Rollout  # Raw sampled tokens, log probabilities, and stop reason.
    response: str  # Decoded visible text used for grading.
    answer: str | None
    correct: bool
    reasoning_tokens: int | None = None
    measurements: Mapping[str, MeasurementValue] = field(default_factory=dict)

    @property
    def completion_tokens(self) -> int:
        return len(self.rollout.tokens)

    @property
    def stop_reason(self) -> str:
        return self.rollout.stop_reason

    @property
    def total_logprob(self) -> float | None:
        if len(self.rollout.logprobs) != self.completion_tokens:
            return None
        total = sum(self.rollout.logprobs, 0.0)
        return total if isfinite(total) else None


# Measurement callbacks compute expensive or experiment-specific observations on demand.
# Register them only for evaluations that need those additional results.
ObservationMeasurement: TypeAlias = Callable[
    [ResponseObservation, "MessageRenderer", Callable[[list[int]], str]], MeasurementValue
]


def first_correct_token(
    observation: ResponseObservation, renderer: MessageRenderer, decode: Callable[[list[int]], str],
) -> int | None:
    gold = renderer.format_question(observation.problem).expected_answer
    return renderer.answer_formatter.first_correct_token(observation.rollout.tokens, gold, decode)
