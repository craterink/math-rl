"""Assign per-token advantages to a group of rollouts."""

from __future__ import annotations

from collections.abc import Sequence
from math import isfinite
from statistics import mean
from typing import Protocol

from tinker_workflows.utils import validate

TokenAdvantages = tuple[tuple[float, ...], ...]


class RLStrategy(Protocol):
    """Map one reward per completion to one advantage per completion token."""

    def advantages(
        self, rewards: Sequence[float], completions: Sequence[Sequence[int]],
    ) -> Sequence[Sequence[float]]:
        ...


class GroupRelativeStrategy:
    """Give each completion's tokens its reward minus the group's mean reward."""

    def advantages(
        self, rewards: Sequence[float], completions: Sequence[Sequence[int]],
    ) -> TokenAdvantages:
        baseline = mean(rewards)
        return tuple((reward - baseline,) * len(tokens)
                     for reward, tokens in zip(rewards, completions, strict=True))


def _validate_advantage_inputs(
    strategy: RLStrategy, rewards: Sequence[float], completions: Sequence[Sequence[int]],
) -> None:
    if not rewards or len(rewards) != len(completions):
        raise ValueError("Supply one reward for each completion in a nonempty group.")


def _validate_token_advantages(
    result: TokenAdvantages, /,
    strategy: RLStrategy, rewards: Sequence[float], completions: Sequence[Sequence[int]],
) -> None:
    if len(result) != len(completions) or any(
        len(row) != len(tokens) or not all(map(isfinite, row))
        for row, tokens in zip(result, completions, strict=True)
    ):
        raise ValueError("An RL strategy must return one finite advantage per completion token.")


@validate(_validate_advantage_inputs, check_output=_validate_token_advantages)
def assign_advantages(
    strategy: RLStrategy, rewards: Sequence[float], completions: Sequence[Sequence[int]],
) -> TokenAdvantages:
    """Return validated, token-aligned advantages as tuples."""
    return tuple(tuple(row) for row in strategy.advantages(rewards, completions))
