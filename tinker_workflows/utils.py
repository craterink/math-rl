"""Utilities shared across workflows."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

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
