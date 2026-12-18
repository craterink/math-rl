"""Benchmarks covering multiple subject areas."""

from __future__ import annotations

from .huggingface import load_rows
from .problem import Problem


def load_mmlu(split: str = "test") -> list[Problem]:
    """Preserve the all-subject row IDs when selecting subjects."""
    data = load_rows(
        "cais/mmlu", "all", split=split, revision="c30699e8356da336a370243923dbaf21066bb9fe",
    )
    rows = []
    for i, row in enumerate(data):
        rows.append(Problem(
            eval_index=i, source_id=f"mmlu/{split}/{i}", subject=row["subject"],
            question=row["question"], choices=row["choices"], choice_labels="ABCD", gold_answer="ABCD"[row["answer"]],
        ))
    return rows
