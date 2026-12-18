"""Question presentation and reference answers."""

from __future__ import annotations

from dataclasses import dataclass
from tinker_workflows.data.problem import Problem, choice_index


@dataclass(frozen=True)
class QuestionFormatter:
    def format_question(self, problem: Problem) -> str:
        return problem["question"]

    def gold_answer(self, problem: Problem) -> str:
        return problem["gold_answer"]

    def labels(self, problem: Problem) -> str | None:
        return None


@dataclass(frozen=True)
class MultipleChoiceQuestionFormatter(QuestionFormatter):
    """Display structured options, optionally replacing their native labels."""

    option_labels: str | None = None

    def labels(self, problem: Problem) -> str | None:
        if "choices" not in problem:
            return None
        native = problem.get("choice_labels", "")
        labels = self.option_labels if self.option_labels is not None else native
        if len(labels) < len(native) or len(set(labels)) != len(labels) or any(c.isspace() for c in labels):
            raise ValueError("Expected enough unique, non-whitespace labels for the choices")
        return labels[:len(native)]

    def gold_answer(self, problem: Problem) -> str:
        labels = self.labels(problem)
        return labels[choice_index(problem)] if labels is not None else super().gold_answer(problem)

    def format_question(self, problem: Problem) -> str:
        labels = self.labels(problem)
        if labels is None or "choices" not in problem:
            return super().format_question(problem)
        choice_index(problem)
        style = problem.get("choice_style", "default")
        separator = {"compact": "\n", "options": "\nOptions:\n"}.get(style, "\n\n")
        template = "({}) {}" if style in ("options", "parentheses") else "{}. {}"
        options = "\n".join(template.format(label, option)
                            for label, option in zip(labels, problem["choices"], strict=True))
        return problem["question"] + separator + options
