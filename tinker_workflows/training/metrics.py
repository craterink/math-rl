"""Metrics reported by a synchronous training phase."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StepMetrics:
    step: int
    optimizer_updates: int
    loss: float | None = None
    eval_accuracy: float | None = None
