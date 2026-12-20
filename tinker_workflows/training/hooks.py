"""Typed extension points for one training run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from inspect import isawaitable
from typing import Generic, TypeVar

from tinker_workflows.evaluation.metrics import MetricSummary
from tinker_workflows.training.backend import TrainingExample

from tinker_workflows.training.evaluation import RolloutGroup

Event = TypeVar("Event")
Observer = Callable[[Event], None | Awaitable[None]]


class Observers(Generic[Event]):
    def __init__(self) -> None:
        self.callbacks: list[Observer[Event]] = []

    async def emit(self, event: Event) -> None:
        for callback in self.callbacks:
            result = callback(event)
            if isawaitable(result):
                await result


@dataclass(frozen=True)
class TrainingRolloutEvent:
    step: int
    group: RolloutGroup


@dataclass(frozen=True)
class LossEvent:
    step: int
    groups: tuple[RolloutGroup, ...]
    examples: tuple[TrainingExample, ...]
    metrics: Mapping[str, float]
    loss: float


@dataclass(frozen=True)
class SnapshotEvent:
    step: int
    optimizer_updates: int
    save_checkpoint: Callable[[str], Awaitable[str]]


@dataclass(frozen=True)
class EvaluationEvent:
    step: int
    groups: tuple[RolloutGroup, ...]
    accuracy: float
    metrics: Mapping[str, MetricSummary] = field(default_factory=dict)


class TrainerHooks:
    """Hook registry. Observers and transforms run in registration order."""

    def __init__(self) -> None:
        self.training_rollout = Observers[TrainingRolloutEvent]()
        self.after_loss = Observers[LossEvent]()
        self.after_snapshot = Observers[SnapshotEvent]()
        self.after_evaluation = Observers[EvaluationEvent]()
