"""Math benchmarks."""

from __future__ import annotations

from tinker_workflows.evaluation.formatting import BOXED

from .problem import Problem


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
