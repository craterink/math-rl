"""Observed properties of a single sampled response."""

from __future__ import annotations

from dataclasses import dataclass

from tinker_workflows.data.benchmarks import Problem


@dataclass(frozen=True)
class ResponseObservation:
    problem: Problem
    response: str
    answer: str | None
    correct: bool
    completion_tokens: int
    stop_reason: str
    reasoning_tokens: int | None = None
