"""Load datasets into the shared training and evaluation row format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

from .math import load_aime2025, load_gsm8k, load_math500, load_math_lighteval
from .problem import Problem as Problem


BENCHMARKS = ("gsm8k", "math500", "aime2025", "math_lighteval")
LEVEL_BENCHMARKS = ("math500", "math_lighteval")


def load_benchmark(name: str, split: str | None = None, *, level: int | None = None) -> list[Problem]:
    """Return rows with eval_index, question, gold_answer, and dataset metadata."""
    if level is not None and name not in LEVEL_BENCHMARKS:
        raise ValueError(f"{name} does not support filtering by level")
    if name == "gsm8k":
        return load_gsm8k(split or "test")
    if name == "math500":
        return load_math500(split or "test", level=level)
    if name == "aime2025":
        return load_aime2025(split or "train")
    if name == "math_lighteval":
        return load_math_lighteval(split or "train", level=level)
    raise ValueError(f"Unknown benchmark: {name}")


def load_jsonl(path: Path) -> list[Problem]:
    """Read rows with unique integer IDs and nonempty questions and answers."""
    rows: list[Problem] = []
    ids: set[int] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        index = row.get("eval_index") if isinstance(row, dict) else None
        if type(index) is not int or index in ids:
            raise ValueError("Every row needs a unique integer eval_index.")
        if any(not isinstance(row.get(key), str) or not row[key].strip()
               for key in ("question", "gold_answer")):
            raise ValueError("Every row needs nonempty question and gold_answer strings.")
        if "explanation" in row and not isinstance(row["explanation"], str):
            raise ValueError("A problem explanation must be a string.")
        ids.add(index)
        rows.append(cast(Problem, row))
    if not rows:
        raise ValueError("The dataset is empty.")
    return rows
