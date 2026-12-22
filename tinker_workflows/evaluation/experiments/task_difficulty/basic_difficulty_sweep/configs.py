"""Configuration for the basic difficulty sweep."""

from dataclasses import dataclass

from ..inkling_difficulty.configs import InklingExperimentConfig


@dataclass(frozen=True)
class DifficultyConfig(InklingExperimentConfig):
    reasoning_budget: int = 8_192
