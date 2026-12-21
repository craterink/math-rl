"""Shared MATH sample and direct-answer scoring for difficulty experiments."""
import random
import re

from tinker_workflows.data.math import load_math500
from tinker_workflows.data.problem import matches_math


def math_panel():
    rng = random.Random(94)
    rows = load_math500()
    for level in range(1, 6):
        subset = [r for r in rows if r.level == level]
        for row in rng.sample(subset, 25):
            yield f"L{level}", row.eval_index, row.question, row.gold_answer


def clean(text):
    # Ignore cosmetic LaTeX spacing between matrix rows.
    return re.sub(r"(?<=\\\\)\[[-.0-9]+(?:pt|em|ex)\]", "", text)


def first_box_end(text):
    # The prompt already contains the opening box. Ignore any later answers.
    depth = 1
    for index, char in enumerate(text):
        if index and text[index - 1] == "\\":
            continue
        depth += (char == "{") - (char == "}")
        if depth == 0:
            return index + 1
    return None


def instant_correct(text, gold):
    end = first_box_end(text)
    if end is None:
        return False
    answer = clean(text[:end - 1].strip())
    leak = re.search(r"<\||<think|\\boxed|\b(because|therefore|since|hence|thus|first we)\b", answer, re.I)
    return bool(answer and not leak and matches_math(answer, gold))
