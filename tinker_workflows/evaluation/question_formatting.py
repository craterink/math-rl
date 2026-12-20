"""Question presentation and reference answers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from string import ascii_uppercase
from tinker_workflows.data.problem import FreeResponseProblem, MCProblem, ParsedAnswer, ParsedChoiceAnswer, ParsedFreeResponseAnswer, Problem


@dataclass(frozen=True)
class FormattedQuestion:
    text: str
    expected_answer: str
    valid_labels: str | None = None


class QuestionFormatter(ABC):
    @abstractmethod
    def format_question(self, problem: Problem) -> FormattedQuestion: ...

    @abstractmethod
    def parse_answer(self, problem: Problem, answer: str | None) -> ParsedAnswer: ...


@dataclass(frozen=True)
class FreeResponseQuestionFormatter(QuestionFormatter):
    def format_question(self, problem: Problem) -> FormattedQuestion:
        if not isinstance(problem, FreeResponseProblem):
            raise ValueError("Expected a free-response problem")
        return FormattedQuestion(problem.question, problem.gold_answer)

    def parse_answer(self, problem: Problem, answer: str | None) -> ParsedAnswer:
        if not isinstance(problem, FreeResponseProblem):
            raise ValueError("Expected a free-response problem")
        if answer is None:
            return None
        return ParsedFreeResponseAnswer(kind="free_response", text=answer)


@dataclass(frozen=True)
class MultipleChoiceQuestionFormatter(QuestionFormatter):
    """Format canonical choices and their expected answer in one operation."""

    option_labels: str = ascii_uppercase
    separator: str = "\n\n"
    option_template: str = "{label}. {choice}"

    def format_question(self, problem: Problem) -> FormattedQuestion:
        if not isinstance(problem, MCProblem):
            raise ValueError("Expected a multiple-choice problem")
        index = problem.get_correct_choice()
        labels = self._labels_for(problem)
        options = "\n".join(self.option_template.format(label=label, choice=choice)
                            for label, choice in zip(labels, problem.choices, strict=True))
        return FormattedQuestion(problem.question + self.separator + options, labels[index], labels)

    def parse_answer(self, problem: Problem, answer: str | None) -> ParsedAnswer:
        """Translate the displayed option label to its canonical choice position."""
        if not isinstance(problem, MCProblem):
            raise ValueError("Expected a multiple-choice problem")
        labels = self._labels_for(problem)
        if answer is None or len(answer) != 1 or answer not in labels:
            return None
        return ParsedChoiceAnswer(kind="multiple_choice", index=labels.index(answer))

    def _labels_for(self, problem: MCProblem) -> str:
        labels = self.option_labels
        count = len(problem.choices)
        if len(labels) < count or len(set(labels)) != len(labels) or any(c.isspace() for c in labels):
            raise ValueError("Expected enough unique, non-whitespace labels for the choices")
        return labels[:count]


QUESTION_FORMATTERS: dict[str, QuestionFormatter] = {
    "free-response": FreeResponseQuestionFormatter(),
    "multiple-choice": MultipleChoiceQuestionFormatter(),
}


def configure_question_formatter(
    default: QuestionFormatter, name: str | None = None, choice_labels: str | None = None,
) -> QuestionFormatter:
    formatter = QUESTION_FORMATTERS[name] if name is not None else default
    if choice_labels is None:
        return formatter
    if not isinstance(formatter, MultipleChoiceQuestionFormatter):
        raise ValueError("--choice-labels requires a multiple-choice question formatter.")
    return replace(formatter, option_labels=choice_labels)
