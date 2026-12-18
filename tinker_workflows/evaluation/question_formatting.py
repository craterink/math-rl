"""Question presentation and reference answers."""

from __future__ import annotations

from dataclasses import dataclass
from tinker_workflows.data.problem import Problem


@dataclass(frozen=True)
class QuestionFormatter:
    def format_question(self, problem: Problem) -> str:
        return problem["question"]

    def gold_answer(self, problem: Problem) -> str:
        return problem["gold_answer"]

    def labels(self, problem: Problem) -> str | None:
        return None
