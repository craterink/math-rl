"""Observe evaluation samples before and after grading."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.hooks import Observer, Observers

from .backend import Completion

if TYPE_CHECKING:
    from .evaluate import ScoredSample


@dataclass(frozen=True)
class SampleEvent:
    problem: Problem
    sample_index: int
    completion: Completion


@dataclass(frozen=True)
class GradeEvent:
    sample: ScoredSample


class EvaluationHooks:
    def __init__(self) -> None:
        self.after_sample = Observers[SampleEvent]()
        self.after_grade = Observers[GradeEvent]()

    def register_after_sample(self, callback: Observer[SampleEvent]) -> None:
        self.after_sample.callbacks.append(callback)

    def register_after_grade(self, callback: Observer[GradeEvent]) -> None:
        self.after_grade.callbacks.append(callback)
