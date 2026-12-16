"""Answer instructions, extraction, and grading for math reasoning."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from math_verify import parse, verify

BOX_START = r"\boxed{"


def format_box(answer: str) -> str:
    return BOX_START + answer + "}"


def box_at(text: str, start: int) -> tuple[str | None, int | None]:
    """Return the content and exclusive end of the box at the given offset."""
    start += len(BOX_START)
    depth = 1
    for end in range(start, len(text)):
        depth += (text[end] == "{") - (text[end] == "}")
        if depth == 0:
            return text[start:end], end + 1
    return None, None


def last_box(text: str) -> str | None:
    start = text.rfind(BOX_START)
    return box_at(text, start)[0] if start >= 0 else None


def last_line(text: str) -> str | None:
    lines = text.strip().splitlines()
    return lines[-1].strip().strip("$") if lines else None


def matches(answer: str | None, gold: str) -> bool:
    return bool(answer is not None and verify(parse(f"${gold}$"), parse(f"${answer}$")))


def first_correct_box_end(text: str, gold: str) -> int | None:
    start = 0
    while (start := text.find(BOX_START, start)) >= 0:
        _, end = box_at(text, start)
        if end is not None and matches(last_box(text[:end]), gold):
            return end
        start += len(BOX_START)
    return None


@dataclass(frozen=True)
class Formatter:
    prompt_suffix: str
    extract_answer: Callable[[str], str | None]
    format_answer: Callable[[str], str] = str
    first_correct_end: Callable[[str, str], int | None] | None = None
    timing_metric: str | None = None

    def grade(self, text: str, gold: str) -> tuple[str | None, bool]:
        answer = self.extract_answer(text)
        return answer, matches(answer, gold)

    def first_correct_token(
        self, tokens: list[int], gold: str, decode_visible: Callable[[list[int]], str],
    ) -> int | None:
        if self.first_correct_end is None:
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
        if self.timing_metric is None:
            return {}
        first = self.first_correct_token(tokens, gold, decode_visible)
        return {
            budget: {self.timing_metric: first if first is not None and first <= budget else None}
            for budget in budgets
        }


BOXED = Formatter(
    r" Write your answer in \boxed{} format.", last_box, format_box,
    first_correct_end=first_correct_box_end, timing_metric="first_correct_box",
)
FINAL_LINE = Formatter("\nPut only the final answer on the last line.", last_line)
FORMATTERS = {"boxed": BOXED, "final-line": FINAL_LINE}


def first_correct_box(
    tokens: list[int], gold_answer: str, decode_visible: Callable[[list[int]], str],
) -> int | None:
    return BOXED.first_correct_token(tokens, gold_answer, decode_visible)
