"""Build chat messages or a worksheet prompt from a math problem."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from tinker_workflows.data.problem import Problem, grade_problem

from .formatting import AnswerFormatter
from .question_formatting import FormattedQuestion, QuestionFormatter, MultipleChoiceQuestionFormatter


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str
    reasoning_content: NotRequired[str]


@dataclass(frozen=True)
class MessageRenderer:
    answer_formatter: AnswerFormatter
    few_shot: Sequence[Message] = ()
    nudges: Sequence[str] = ()
    question_formatter: QuestionFormatter = MultipleChoiceQuestionFormatter()

    def format_question(self, problem: Problem) -> FormattedQuestion:
        return self.question_formatter.format_question(problem)

    def grade(self, problem: Problem, text: str) -> tuple[str | None, bool]:
        question = self.format_question(problem)
        extracted = self.answer_formatter.extract_answer(text)
        answer = question.parse_answer(extracted)
        return extracted if answer is not None else None, grade_problem(problem, answer)

    def render(self, problem: Problem | FormattedQuestion | str) -> list[Message]:
        if isinstance(problem, str):
            question = problem
        else:
            formatted = problem if isinstance(problem, FormattedQuestion) else self.format_question(problem)
            question = formatted.text
        content = question + self.answer_formatter.prompt_suffix
        if self.nudges:
            content += "\n" + "\n".join(self.nudges)
        return [*self.few_shot, {"role": "user", "content": content}]

    def render_worksheet(self, problem: Problem | FormattedQuestion | str) -> str:
        """Render the same messages for a plain completion endpoint."""
        labels = {"user": "Problem", "assistant": "Solution"}
        pieces: list[str] = []
        for message in self.render(problem):
            label = labels[message["role"]]
            separator = "\n\n" if message["role"] == "assistant" else "\n"
            pieces.append(f"{label}: {message['content']}{separator}")
        worksheet = "".join(pieces)
        return worksheet + "Solution:"
