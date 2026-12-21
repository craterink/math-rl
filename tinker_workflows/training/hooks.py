"""Typed extension points for one training run."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from tinker_workflows.hooks import Observer as Observer, Observers
from tinker_workflows.training.backend import TrainingExample

if TYPE_CHECKING:
    from tinker_workflows.training.trainer import RolloutGroup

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


class TrainerHooks:
    """Hook registry. Observers and transforms run in registration order."""

    def __init__(self) -> None:
        self.training_rollout = Observers[TrainingRolloutEvent]()
        self.after_loss = Observers[LossEvent]()
        self.after_snapshot = Observers[SnapshotEvent]()
        self.after_evaluation = Observers[EvaluationEvent]()
