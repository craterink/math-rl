"""Question presentation and reference answers."""

from __future__ import annotations

from dataclasses import dataclass
from tinker_workflows.data.problem import Problem


@dataclass(frozen=True)
class FormattedQuestion:
    text: str
    expected_answer: str
    valid_labels: str | None = None


@dataclass(frozen=True)
class QuestionFormatter:
    def format_question(self, problem: Problem) -> FormattedQuestion:
        return FormattedQuestion(problem["question"], problem["gold_answer"])
