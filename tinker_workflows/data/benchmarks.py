"""Load math datasets into the shared training and evaluation row format."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict, cast

from tinker_workflows.evaluation.formatting import BOXED


class _ProblemFields(TypedDict):
    eval_index: int
    question: str
    gold_answer: str


class Problem(_ProblemFields, total=False):
    source_id: str
    level: int | None
    subject: str
    explanation: str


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


def load_gsm8k(split: str = "test") -> list[Problem]:
    from datasets import load_dataset

    dataset = load_dataset(
        "openai/gsm8k", "main", split=split,
        revision="740312add88f781978c0658806c59bc2815b9866",
    )
    return [
        Problem(eval_index=index, question=row["question"], gold_answer=row["answer"].rsplit("####", 1)[1].strip())
        for index, row in enumerate(dataset)
    ]


def load_math500(split: str = "test", *, level: int | None = None) -> list[Problem]:
    from datasets import load_dataset

    dataset = load_dataset(
        "HuggingFaceH4/MATH-500", split=split,
        revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    )
    return [
        Problem(eval_index=index, question=row["problem"], gold_answer=row["answer"],
             source_id=row["unique_id"], level=int(row["level"]), subject=row["subject"])
        for index, row in enumerate(dataset)
        if level is None or int(row["level"]) == level
    ]


def load_aime2025(split: str = "train") -> list[Problem]:
    from datasets import load_dataset

    dataset = load_dataset(
        "MathArena/aime_2025", split=split,
        revision="c94da77eb22bbd6439e62a323bec18493a421302",
    )
    return [
        Problem(eval_index=row["problem_idx"], question=row["problem"], gold_answer=str(row["answer"]))
        for row in dataset
    ]


def load_math_lighteval(split: str = "train", *, level: int | None = None) -> list[Problem]:
    from datasets import load_dataset

    dataset = load_dataset(
        "DigitalLearningGmbH/MATH-lighteval", "default", split=split,
        revision="0530c78699ea5e8eb5530600900e1f328b48acad",
    )
    rows: list[Problem] = []
    seen: set[str] = set()
    for index, item in enumerate(dataset):
        question = item["problem"]
        label = item["level"].removeprefix("Level ")
        difficulty = int(label) if label.isdecimal() else None
        if (level is not None and difficulty != level) or question in seen:
            continue
        gold = BOXED.extract_answer(item["solution"])
        if gold:
            seen.add(question)
            rows.append(Problem(eval_index=index, question=question, gold_answer=gold,
                             level=difficulty, subject=item["type"]))
    return rows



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
