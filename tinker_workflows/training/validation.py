"""Input checks for Tinker training data."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import wraps
from typing import ParamSpec, TypeVar

import tinker

P = ParamSpec("P")
R = TypeVar("R")


def validate_inputs(check: Callable[P, None]) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Run a validator against a function's arguments before calling it."""
    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def checked(*args: P.args, **kwargs: P.kwargs) -> R:
            check(*args, **kwargs)
            return function(*args, **kwargs)

        return checked

    return decorate


def validate_rollout_provenance(
    prompt: list[int],
    rollout: tinker.SampledSequence,
    advantages: Sequence[float],
    *,
    record_stability: bool,
) -> None:
    if record_stability and not rollout.sequence_id:
        raise ValueError("The selected loss requires recorded rollout provenance.")
