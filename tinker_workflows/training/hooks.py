"""Typed extension points for one training run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from inspect import isawaitable
from typing import TYPE_CHECKING, Generic, TypeVar

from tinker_workflows.training.backend import SamplingParams, TrainingExample

if TYPE_CHECKING:
    from tinker_workflows.training.trainer import RolloutGroup

Event = TypeVar("Event")
Value = TypeVar("Value")
Observer = Callable[[Event], None | Awaitable[None]]
Transform = Callable[[Event, Value], Value | Awaitable[Value]]


class Observers(Generic[Event]):
    def __init__(self) -> None:
        self.callbacks: list[Observer[Event]] = []

    async def emit(self, event: Event) -> None:
        for callback in self.callbacks:
            result = callback(event)
            if isawaitable(result):
                await result


class Transforms(Generic[Event, Value]):
    def __init__(self) -> None:
        self.callbacks: list[Transform[Event, Value]] = []

    async def apply(self, event: Event, value: Value) -> Value:
        for callback in self.callbacks:
            result = callback(event, value)
            value = await result if isawaitable(result) else result
        return value


@dataclass(frozen=True)
class TrainingRolloutEvent:
    step: int
    parameters: SamplingParams
    resample: Callable[[SamplingParams], Awaitable[RolloutGroup]]


@dataclass(frozen=True)
class RewardEvent:
    step: int
    group: RolloutGroup
    correct: tuple[bool, ...]


@dataclass(frozen=True)
class CreditEvent:
    step: int
    group: RolloutGroup
    completion_index: int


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


class TrainerHooks:
    """Hook registry. Observers and transforms run in registration order."""

    def __init__(self) -> None:
        self.training_rollout: Transforms[TrainingRolloutEvent, RolloutGroup] = Transforms()
        self.reward = Transforms[RewardEvent, tuple[float, ...]]()
        self.credit = Transforms[CreditEvent, tuple[float, ...]]()
        self.after_loss = Observers[LossEvent]()
        self.after_snapshot = Observers[SnapshotEvent]()
        self.after_evaluation = Observers[EvaluationEvent]()
