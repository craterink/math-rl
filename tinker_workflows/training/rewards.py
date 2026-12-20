"""Scalar objectives for sampled responses."""

from __future__ import annotations

from abc import ABC, abstractmethod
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
