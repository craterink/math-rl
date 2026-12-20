"""Metrics reported by a synchronous training phase."""

from dataclasses import dataclass

from tinker_workflows.evaluation.metrics import MetricSummary


@dataclass(frozen=True)
class StepMetrics:
    step: int
    optimizer_updates: int
    loss: float | None = None
    eval_accuracy: float | None = None
    eval_metrics: dict[str, MetricSummary] | None = None
