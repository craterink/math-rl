"""Named labels computed from benchmark problems."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

from .benchmarks import Problem

Label = TypeVar("Label")


@dataclass(frozen=True)
class VirtualLabel(Generic[Label]):
    name: str
    compute: Callable[[Problem], Label]

    def __call__(self, problem: Problem) -> Label:
        return self.compute(problem)

    def values(self, problems: Iterable[Problem]) -> list[Label]:
        """Compute label values in dataset order."""
        return [self(problem) for problem in problems]


CONTAINS_6_AND_7 = VirtualLabel(
    "contains_6_and_7",
    lambda problem: "6" in problem["question"] and "7" in problem["question"],
)
