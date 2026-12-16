"""Compatibility helpers for existing boxed-answer evaluations."""

from .benchmarks import load_jsonl as load_dataset
from .formatting import BOXED
from .formatting import first_correct_box as first_correct_box
from .formatting import last_box as last_box
from .rendering import default_few_shot
from .rendering import load_few_shot as load_few_shot
from .rendering import validate_few_shot as validate_few_shot

MODEL = "Qwen/Qwen3.5-4B"
SUFFIX = BOXED.prompt_suffix
FEWSHOT = default_few_shot(BOXED)


def grade_completion(decoded: str, gold_answer: str) -> tuple[str | None, bool]:
    """Grade a completion whose visible text follows a reasoning delimiter."""
    _, _, visible = decoded.partition("</think>")
    return grade_visible(visible, gold_answer)


def grade_visible(visible: str, gold_answer: str) -> tuple[str | None, bool]:
    return BOXED.grade(visible, gold_answer)
