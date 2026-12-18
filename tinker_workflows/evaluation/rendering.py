"""Build chat messages or a worksheet prompt from a math problem."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from tinker_workflows.data.benchmarks import Problem

from .formatting import AnswerFormatter


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str
    reasoning_content: NotRequired[str]


@dataclass(frozen=True)
class MessageRenderer:
    answer_formatter: AnswerFormatter
    few_shot: Sequence[Message] = ()
    nudges: Sequence[str] = ()

    def render(self, problem: Problem | str) -> list[Message]:
        question = problem if isinstance(problem, str) else problem["question"]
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
