"""Load datasets into the shared training and evaluation row format."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from . import general_reasoning, math, multi_domain, science
from .math import load_aime2025, load_gsm8k, load_math500, load_math_lighteval
from .problem import Problem as Problem


_CHOICE_LOADERS = {
    "gpqa_diamond": science.load_gpqa_diamond,
    "bbh_date_understanding": general_reasoning.load_date_understanding,
    "bbh_logical_deduction_seven_objects": general_reasoning.load_logical_deduction_seven_objects,
    "mmlu": multi_domain.load_mmlu,
}
_LOADERS = {
    **_CHOICE_LOADERS,
    "biology": science.load_biology,
    "gsm8k": load_gsm8k,
    "math500": load_math500,
    "aime2025": load_aime2025,
    "math_lighteval": load_math_lighteval,
    "gsm8k_platinum": math.load_gsm8k_platinum,
    "amc": math.load_amc,
    "olympiadbench": math.load_olympiadbench,
    "omni_math": math.load_omni_math,
}
BENCHMARKS = tuple(_LOADERS)
LEVEL_BENCHMARKS = ("math500", "math_lighteval")


def default_answer_format(name: str | None) -> str:
    if name == "biology":
        return "numbered-choice"
    return "choice" if name in _CHOICE_LOADERS else "boxed"


def load_benchmark(
    name: str, split: str | None = None, *, level: int | None = None, subjects: Sequence[str] | None = None,
) -> list[Problem]:
    """Return rows with eval_index, question, gold_answer, and dataset metadata."""
    if level is not None and name not in LEVEL_BENCHMARKS:
        raise ValueError(f"{name} does not support filtering by level")
    if subjects:
        if name != "mmlu":
            raise ValueError("Subject filtering requires MMLU")
        return multi_domain.load_mmlu(split or "test", subjects=subjects)
    if name not in _LOADERS:
        raise ValueError(f"Unknown benchmark: {name}")
    if name == "math500":
        return load_math500(split or "test", level=level)
    if name == "math_lighteval":
        return load_math_lighteval(split or "train", level=level)
    loader = _LOADERS[name]
    return loader(split) if split else loader()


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
