"""Canonical math and multiple-choice problems."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import MISSING, dataclass, field, fields, replace
from typing import Literal, Self, TypeGuard, TypedDict

from math_verify import parse, verify


class ParsedFreeResponseAnswer(TypedDict):
    kind: Literal["free_response"]
    text: str


class ParsedChoiceAnswer(TypedDict):
    kind: Literal["multiple_choice"]
    index: int


ParsedAnswer = ParsedFreeResponseAnswer | ParsedChoiceAnswer | None


def is_free_response_answer(answer: ParsedAnswer) -> TypeGuard[ParsedFreeResponseAnswer]:
    return answer is not None and answer["kind"] == "free_response"


def is_choice_answer(answer: ParsedAnswer) -> TypeGuard[ParsedChoiceAnswer]:
    return answer is not None and answer["kind"] == "multiple_choice"


def matches_math(answer: str | None, gold: str) -> bool:
    return bool(answer is not None and verify(parse(f"${gold}$"), parse(f"${answer}$")))


@dataclass(frozen=True, kw_only=True)
class Problem(ABC):
    eval_index: int
    question: str
    source_id: str | None = None
    level: int | None = None
    subject: str | None = None
    explanation: str | None = None
    group_id: str | None = None
    extra_fields: dict[str, object] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        if type(self.eval_index) is not int:
            raise ValueError("Every problem needs an integer eval_index.")
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("Every problem needs a nonempty question.")
        if self.explanation is not None and not isinstance(self.explanation, str):
            raise ValueError("A problem explanation must be a string.")
        if self.group_id is not None and (not isinstance(self.group_id, str) or not self.group_id.strip()):
            raise ValueError("A group_id must be a nonempty string.")

    @abstractmethod
    def grade(self, answer: ParsedAnswer) -> bool:
        """Grade a canonical answer independently of the displayed format."""

    def to_dict(self) -> dict[str, object]:
        """Serialize the canonical problem and any original dataset metadata."""
        row = dict(self.extra_fields)
        row.update(
            (item.name, value)
            for item in fields(self)
            if item.name != "extra_fields" and (value := getattr(self, item.name)) is not None
        )
        return row

    @classmethod
    def from_dict(cls, value: object) -> Self:
        """Construct this concrete problem type from its JSONL fields."""
        if not isinstance(value, dict):
            raise ValueError("Every problem must be an object.")
        if "eval_index" not in value or "question" not in value:
            raise ValueError("Every problem needs an eval_index and question.")
        if "explanation" in value and not isinstance(value["explanation"], str):
            raise ValueError("A problem explanation must be a string.")
        if "group_id" in value and (not isinstance(value["group_id"], str) or not value["group_id"].strip()):
            raise ValueError("A group_id must be a nonempty string.")
        problem_fields = [item for item in fields(cls) if item.name != "extra_fields"]
        missing = [item.name for item in problem_fields
                   if item.default is MISSING and item.default_factory is MISSING and item.name not in value]
        if missing:
            raise ValueError(f"Missing required problem fields: {', '.join(missing)}")
        names = {item.name for item in problem_fields}
        known = {name: value[name] for name in names if name in value}
        extra = {name: item for name, item in value.items() if name not in names or item is None}
        return cls(**known, extra_fields=extra)


@dataclass(frozen=True, kw_only=True)
class FreeResponseProblem(Problem):
    gold_answer: str

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.gold_answer, str) or not self.gold_answer.strip():
            raise ValueError("Free-response rows require a nonempty gold_answer.")

    def grade(self, answer: ParsedAnswer) -> bool:
        return is_free_response_answer(answer) and matches_math(answer["text"], self.gold_answer)


@dataclass(frozen=True, kw_only=True)
class MCProblem(Problem):
    choices: list[str]
    correct_choice_index: int

    @classmethod
    def from_dict(cls, value: object) -> Self:
        if isinstance(value, dict) and any(key in value for key in ("gold_answer", "choice_labels", "choice_style")):
            raise ValueError("Multiple-choice data must use canonical choices and an answer index.")
        return super().from_dict(value)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.get_correct_choice()

    def get_correct_choice(self) -> int:
        """Return the zero-based correct choice index."""
        if (not isinstance(self.choices, list) or len(self.choices) < 2
                or any(not isinstance(choice, str) or not choice.strip() for choice in self.choices)
                or type(self.correct_choice_index) is not int
                or not 0 <= self.correct_choice_index < len(self.choices)):
            raise ValueError("Expected at least two nonempty choices and a valid correct_choice_index")
        return self.correct_choice_index

    def grade(self, answer: ParsedAnswer) -> bool:
        return (is_choice_answer(answer)
                and type(answer["index"]) is int and answer["index"] == self.correct_choice_index)

    def permute_choices(self, order: list[int]) -> MCProblem:
        """Reorder options and move the correct index with its option."""
        index = self.get_correct_choice()
        if sorted(order) != list(range(len(self.choices))):
            raise ValueError("Expected a permutation of the choice indices")
        return replace(self, choices=[self.choices[i] for i in order], correct_choice_index=order.index(index))
