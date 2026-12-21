"""Math benchmarks."""

from __future__ import annotations

from tinker_workflows.evaluation.formatting import BOXED

from .huggingface import load_rows
from .problem import Problem, FreeResponseProblem


def load_gsm8k(split: str = "test") -> list[Problem]:
    dataset = load_rows(
        "openai/gsm8k", "main", split=split,
        revision="740312add88f781978c0658806c59bc2815b9866",
    )
    return [
        FreeResponseProblem(eval_index=index, question=row["question"], gold_answer=row["answer"].rsplit("####", 1)[1].strip())
        for index, row in enumerate(dataset)
    ]


def load_math500(split: str = "test", *, level: int | None = None) -> list[Problem]:
    dataset = load_rows(
        "HuggingFaceH4/MATH-500", split=split,
        revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
    )
    return [
        FreeResponseProblem(eval_index=index, question=row["problem"], gold_answer=row["answer"],
             source_id=row["unique_id"], level=int(row["level"]), subject=row["subject"])
        for index, row in enumerate(dataset)
        if level is None or int(row["level"]) == level
    ]


def load_aime2025(split: str = "train") -> list[Problem]:
    dataset = load_rows(
        "MathArena/aime_2025", split=split,
        revision="c94da77eb22bbd6439e62a323bec18493a421302",
    )
    return [
        FreeResponseProblem(eval_index=row["problem_idx"], question=row["problem"], gold_answer=str(row["answer"]))
        for row in dataset
    ]


def load_aime2026(split: str = "train") -> list[Problem]:
    data = load_rows(
        "MathArena/aime_2026", split=split,
        revision="d61f486805306e6e6b5913504c07763a99e1b112",
    )
    return [
        FreeResponseProblem(eval_index=row["problem_idx"], question=row["problem"], gold_answer=str(row["answer"]))
        for row in data
    ]


def load_hmmt_feb2026(split: str = "train") -> list[Problem]:
    data = load_rows(
        "MathArena/hmmt_feb_2026", split=split,
        revision="589a53fe152febc0f4f99f3e561007bf8da8e664",
    )
    return [
        FreeResponseProblem(eval_index=row["problem_idx"], question=row["problem"], gold_answer=str(row["answer"]),
                            subject="; ".join(row["problem_type"]))
        for row in data
    ]


def load_math_lighteval(split: str = "train", *, level: int | None = None) -> list[Problem]:
    dataset = load_rows(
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
            rows.append(FreeResponseProblem(eval_index=index, question=question, gold_answer=gold,
                             level=difficulty, subject=item["type"]))
    return rows


def load_gsm8k_platinum(split: str = "test") -> list[Problem]:
    data = load_rows(
        "madrylab/gsm8k-platinum", "main", split=split,
        revision="e762492455a1cf7967de89f05b6bef72fc713b66",
    )
    return [
        FreeResponseProblem(eval_index=i, question=row["question"], gold_answer=row["answer"].rsplit("####", 1)[1].strip())
        for i, row in enumerate(data)
    ]


def load_amc(split: str = "train") -> list[Problem]:
    """AIMO's integer-answer AMC validation set, published under train."""
    data = load_rows(
        "project-numina/aimo-validation-amc", split=split,
        revision="69d78a4a2c840e82d69af6bc742bda09005f6316",
    )
    return [
        FreeResponseProblem(eval_index=i, source_id=row["url"], question=row["problem"], gold_answer=str(int(row["answer"])))
        for i, row in enumerate(data)
    ]


def load_olympiadbench(split: str = "train") -> list[Problem]:
    """English, text-only competition math with one open-ended answer."""
    data = load_rows(
        "Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split=split,
        revision="91184b52131e7fc9455fef848035173aea8cc01a",
    )
    return [
        FreeResponseProblem(eval_index=i, source_id=str(row["id"]), question=row["question"],
                gold_answer=row["final_answer"][0], subject=row["subfield"])
        for i, row in enumerate(data) if not row["is_multiple_answer"]
    ]


def load_omni_math(split: str = "test") -> list[Problem]:
    data = load_rows(
        "KbsdJames/Omni-MATH", split=split,
        revision="40ba231d8f16e29ecd40e6407e2c8640145a8f62",
    )
    return [
        FreeResponseProblem(eval_index=i, question=row["problem"], gold_answer=row["answer"].strip(),
                subject="; ".join(row["domain"]))
        for i, row in enumerate(data) if row["answer"].strip()
    ]
