"""Answer instructions, extraction, and grading for benchmark responses."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from typing import ClassVar

from math_verify import parse, verify


def matches(answer: str | None, gold: str) -> bool:
    return bool(answer is not None and verify(parse(f"${gold}$"), parse(f"${answer}$")))


class AnswerFormatter(ABC):
    """Describe an answer format and grade answers extracted from it."""

    prompt_suffix: ClassVar[str]
    answer_separator: ClassVar[str] = "\n"
    timing_metric: ClassVar[str | None] = None

    @abstractmethod
    def extract_answer(self, text: str) -> str | None:
        """Read the answer from a visible completion."""

    def format_answer(self, answer: str) -> str:
        return answer

    def grade(self, text: str, gold: str, *, labels: str | None = None) -> tuple[str | None, bool]:
        answer = self.extract_answer(text)
        if labels is not None:
            return self.grade_label(answer, gold, labels)
        return answer, matches(answer, gold)

    @staticmethod
    def grade_label(answer: str | None, gold: str, labels: str) -> tuple[str | None, bool]:
        if answer is None or len(answer) != 1 or answer not in labels:
            return None, False
        return answer, answer == gold

    def first_correct_end(self, text: str, gold: str) -> int | None:
        """Return the end of the first correct answer, if timing is supported."""
        return None

    def first_correct_token(
        self, tokens: list[int], gold: str, decode_visible: Callable[[list[int]], str],
    ) -> int | None:
        if self.timing_metric is None:
            return None
        visible = decode_visible(tokens)
        end = self.first_correct_end(visible, gold)
        if end is None:
            return None
        prefix = visible[:end]
        low, high = 1, len(tokens)
        while low < high:
            mid = (low + high) // 2
            if decode_visible(tokens[:mid]).startswith(prefix):
                high = mid
            else:
                low = mid + 1
        return low

    def validation_metrics(
        self, tokens: list[int], gold: str, decode_visible: Callable[[list[int]], str], budgets: Iterable[int],
    ) -> dict[int, dict[str, int | None]]:
        metric = self.timing_metric
        if metric is None:
            return {}
        first = self.first_correct_token(tokens, gold, decode_visible)
        return {
            budget: {metric: first if first is not None and first <= budget else None}
            for budget in budgets
        }


class BoxedAnswerFormatter(AnswerFormatter):
    prompt_suffix = r" Write your answer in \boxed{} format."
    answer_separator = " "
    timing_metric = "first_correct_box"
    _box_start = r"\boxed{"

    def format_answer(self, answer: str) -> str:
        return self._box_start + answer + "}"

    def extract_answer(self, text: str) -> str | None:
        start = text.rfind(self._box_start)
        return self._box_at(text, start)[0] if start >= 0 else None

    def first_correct_end(self, text: str, gold: str) -> int | None:
        start = 0
        while (start := text.find(self._box_start, start)) >= 0:
            _, end = self._box_at(text, start)
            if end is not None and matches(self.extract_answer(text[:end]), gold):
                return end
            start += len(self._box_start)
        return None

    def _box_at(self, text: str, start: int) -> tuple[str | None, int | None]:
        start += len(self._box_start)
        depth = 1
        for end in range(start, len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                return text[start:end], end + 1
        return None, None


class FinalLineAnswerFormatter(AnswerFormatter):
    prompt_suffix = "\nPut only the final answer on the last line."

    def extract_answer(self, text: str) -> str | None:
        lines = text.strip().splitlines()
        return lines[-1].strip().strip("$") if lines else None


class MultipleChoiceAnswerFormatter(AnswerFormatter):
    """Grade only a standalone option label on the final visible line."""

    prompt_suffix = "\nPut only the chosen option label on the last line."

    def __init__(self, labels: str = "ABCDEFG") -> None:
        if not labels or len(set(labels)) != len(labels) or any(c.isspace() for c in labels):
            raise ValueError("Expected unique, non-whitespace option labels")
        self.labels = labels

    def extract_answer(self, text: str) -> str | None:
        lines = text.strip().splitlines()
        answer = lines[-1].strip() if lines else ""
        return answer if len(answer) == 1 and answer in self.labels else None

    def grade(self, text: str, gold: str, *, labels: str | None = None) -> tuple[str | None, bool]:
        lines = text.strip().splitlines()
        answer = lines[-1].strip() if lines else None
        return self.grade_label(answer, gold, labels if labels is not None else self.labels)


BOXED = BoxedAnswerFormatter()
FINAL_LINE = FinalLineAnswerFormatter()
ANSWER_FORMATTERS: dict[str, AnswerFormatter] = {
    "boxed": BOXED,
    "final-line": FINAL_LINE,
    "choice": MultipleChoiceAnswerFormatter(),
    "numbered-choice": MultipleChoiceAnswerFormatter("123456789"),
}
