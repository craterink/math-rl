"""Build chat messages or a worksheet prompt from a math problem."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

from .benchmarks import Problem
from .formatting import BOXED, Formatter


class Message(TypedDict):
    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class Renderer:
    formatter: Formatter
    few_shot: Sequence[Message] = ()
    nudges: Sequence[str] = ()

    def render(self, problem: Problem | str) -> list[Message]:
        question = problem if isinstance(problem, str) else problem["question"]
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


def default_few_shot(formatter: Formatter) -> list[Message]:
    question = "How many r's are in strawberry?"
    explanation = (
        "Let's spell the word out and number all the letters: 1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. "
        "We have r's at positions 3, 8, and 9."
    )
    separator = " " if formatter is BOXED else "\n"
    return [
        {"role": "user", "content": question + formatter.prompt_suffix},
        {"role": "assistant", "content": explanation + separator + formatter.format_answer("3")},
    ]


def validate_few_shot(messages: object) -> list[Message]:
    if not isinstance(messages, list) or len(messages) % 2:
        raise ValueError("Few-shot JSON must contain complete user/assistant pairs.")
    result: list[Message] = []
    for index, message in enumerate(messages):
        role: Literal["user", "assistant"] = "assistant" if index % 2 else "user"
        if (not isinstance(message, dict) or message.get("role") != role
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Few-shot messages must alternate user and assistant with nonempty text.")
        result.append({"role": role, "content": message["content"]})
    return result


def load_few_shot(choice: str, directory: Path, formatter: Formatter = BOXED) -> list[Message]:
    if choice == "default":
        return default_few_shot(formatter)
    if choice == "off":
        return []
    return validate_few_shot(json.loads((directory / choice).read_text()))
