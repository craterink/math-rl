from __future__ import annotations

from typing import TypedDict


class _RequiredProblemFields(TypedDict):
    eval_index: int
    question: str


class ProblemBase(_RequiredProblemFields, total=False):
    source_id: str
    level: int | None
    subject: str
    explanation: str


class FreeResponseProblem(ProblemBase):
    gold_answer: str


Problem = FreeResponseProblem
