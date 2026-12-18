"""Build chat messages or a worksheet prompt from a math problem."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from tinker_workflows.data.problem import Problem

from .formatting import AnswerFormatter
from .question_formatting import QuestionFormatter, MultipleChoiceQuestionFormatter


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

    def labels(self, problem: Problem) -> str | None:
        return self.question_formatter.labels(problem)

    def gold_answer(self, problem: Problem) -> str:
        return self.question_formatter.gold_answer(problem)

    def grade(self, problem: Problem, text: str) -> tuple[str | None, bool]:
        return self.answer_formatter.grade(text, self.gold_answer(problem), labels=self.labels(problem))

    def render(self, problem: Problem | str) -> list[Message]:
        question = problem if isinstance(problem, str) else self.question_formatter.format_question(problem)
        content = question + self.answer_formatter.prompt_suffix
        if self.nudges:
            content += "\n" + "\n".join(self.nudges)
        return [*self.few_shot, {"role": "user", "content": content}]

    def render_worksheet(self, problem: Problem | str) -> str:
        """Render the same messages for a plain completion endpoint."""
        labels = {"user": "Problem", "assistant": "Solution"}
        pieces: list[str] = []
        for message in self.render(problem):
            label = labels[message["role"]]
            separator = "\n\n" if message["role"] == "assistant" else "\n"
            pieces.append(f"{label}: {message['content']}{separator}")
        worksheet = "".join(pieces)
        return worksheet + "Solution:"
