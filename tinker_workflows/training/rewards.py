"""Scalar objectives for sampled responses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from tinker_workflows.evaluation.observations import ResponseObservation


class RewardFunction(ABC):
    def __call__(self, observation: ResponseObservation) -> float:
        value = float(self._reward(observation))
        if not isfinite(value):
            raise ValueError("Reward functions must return finite scalars.")
        return value

    @abstractmethod
    def _reward(self, observation: ResponseObservation) -> float:
        """Score one sampled response."""


class CorrectnessReward(RewardFunction):
    def _reward(self, observation: ResponseObservation) -> float:
        return float(observation.correct)


@dataclass(frozen=True)
class ConditionalReward(RewardFunction):
    condition: Callable[[ResponseObservation], bool]
    when_true: RewardFunction
    when_false: RewardFunction

    def _reward(self, observation: ResponseObservation) -> float:
        function = self.when_true if self.condition(observation) else self.when_false
        return function(observation)


@dataclass(frozen=True)
class WeightedReward(RewardFunction):
    terms: tuple[tuple[float, RewardFunction], ...]

    def __post_init__(self) -> None:
        if not self.terms or any(not isfinite(weight) for weight, _ in self.terms):
            raise ValueError("Supply at least one reward term with a finite weight.")

    def _reward(self, observation: ResponseObservation) -> float:
        return sum(weight * function(observation) for weight, function in self.terms)
