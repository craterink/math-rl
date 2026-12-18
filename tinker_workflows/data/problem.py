from __future__ import annotations

from typing import TypedDict


class _ProblemFields(TypedDict):
    eval_index: int
    question: str
    gold_answer: str


class Problem(_ProblemFields, total=False):
    source_id: str
    level: int | None
    subject: str
    explanation: str
    pair: str
    cohort: str
