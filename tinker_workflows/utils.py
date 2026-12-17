"""Utilities shared across workflows."""

from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Concatenate, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


def validate(
    check_input: Callable[P, None] | None = None,
    *,
    check_output: Callable[Concatenate[R, P], None] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Check a synchronous call's arguments, result, or both."""
    def decorate(function: Callable[P, R]) -> Callable[P, R]:
        @wraps(function)
        def checked(*args: P.args, **kwargs: P.kwargs) -> R:
            if check_input is not None:
                check_input(*args, **kwargs)
            result = function(*args, **kwargs)
            if check_output is not None:
                check_output(result, *args, **kwargs)
            return result

        return checked

    return decorate
