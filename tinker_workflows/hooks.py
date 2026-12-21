"""Typed observers shared by training and evaluation."""

from collections.abc import Awaitable, Callable
from inspect import isawaitable
from typing import Generic, TypeVar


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
