"""Question presentation and reference answers."""

from __future__ import annotations

from dataclasses import dataclass
from string import ascii_uppercase
from tinker_workflows.data.problem import ParsedAnswer, Problem, choice_index


@dataclass(frozen=True)
class FormattedQuestion:
    text: str
    expected_answer: str
    valid_labels: str | None = None

    def parse_answer(self, answer: str | None) -> ParsedAnswer:
        """Translate a displayed label to its canonical choice position."""
        if answer is None or self.valid_labels is None:
            return answer
        if len(answer) != 1 or answer not in self.valid_labels:
            return None
        return self.valid_labels.index(answer)


@dataclass(frozen=True)
class QuestionFormatter:
    def format_question(self, problem: Problem) -> FormattedQuestion:
        if "choices" in problem:
            raise ValueError("Use MultipleChoiceQuestionFormatter to render choices")
        return FormattedQuestion(problem["question"], problem["gold_answer"])


@dataclass(frozen=True)
class MultipleChoiceQuestionFormatter(QuestionFormatter):
    """Format canonical choices and their expected answer in one operation."""

    option_labels: str = ascii_uppercase
    separator: str = "\n\n"
    option_template: str = "{label}. {choice}"

    def format_question(self, problem: Problem) -> FormattedQuestion:
        if "choices" not in problem:
            return super().format_question(problem)
        index = choice_index(problem)
        labels = self.option_labels
        count = len(problem["choices"])
        if len(labels) < count or len(set(labels)) != len(labels) or any(c.isspace() for c in labels):
            raise ValueError("Expected enough unique, non-whitespace labels for the choices")
        labels = labels[:count]
        options = "\n".join(self.option_template.format(label=label, choice=choice)
                            for label, choice in zip(labels, problem["choices"], strict=True))
        return FormattedQuestion(problem["question"] + self.separator + options, labels[index], labels)
