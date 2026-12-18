"""Build chat messages or a worksheet prompt from a math problem."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

from tinker_workflows.data.problem import Problem, choice_index

from .formatting import Formatter, MultipleChoiceFormatter


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str
    reasoning_content: NotRequired[str]


@dataclass(frozen=True)
class Renderer:
    formatter: Formatter
    few_shot: Sequence[Message] = ()
    nudges: Sequence[str] = ()

    def labels(self, problem: Problem) -> str:
        labels = problem.get("choice_labels", "")
        if isinstance(self.formatter, MultipleChoiceFormatter):
            if len(labels) > len(self.formatter.labels):
                raise ValueError("Not enough labels for the answer choices")
            return self.formatter.labels[:len(labels)]
        return labels

    def gold_answer(self, problem: Problem) -> str:
        if "choices" in problem:
            return self.labels(problem)[choice_index(problem)]
        return problem["gold_answer"]

    def grade(self, problem: Problem, text: str) -> tuple[str | None, bool]:
        gold = self.gold_answer(problem)
        if "choices" in problem:
            answer = self.formatter.extract_answer(text)
            if answer is None or len(answer) != 1 or answer not in self.labels(problem):
                return None, False
            return answer, answer == gold
        return self.formatter.grade(text, gold)

    def render(self, problem: Problem | str) -> list[Message]:
        question = problem if isinstance(problem, str) else problem["question"]
        if not isinstance(problem, str) and "choices" in problem:
            choice_index(problem)
            style = problem.get("choice_style", "default")
            separator = {"compact": "\n", "options": "\nOptions:\n"}.get(style, "\n\n")
            template = "({}) {}" if style in ("options", "parentheses") else "{}. {}"
            question += separator + "\n".join(
                template.format(label, option)
                for label, option in zip(self.labels(problem), problem["choices"], strict=True)
            )
        content = question + self.formatter.prompt_suffix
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
