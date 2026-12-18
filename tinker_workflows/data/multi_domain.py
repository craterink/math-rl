"""Benchmarks covering multiple subject areas."""

from __future__ import annotations

from collections.abc import Sequence

from .huggingface import load_rows
from .problem import Problem


def load_mmlu(split: str = "test", *, subjects: Sequence[str] | None = None) -> list[Problem]:
    """Preserve the all-subject row IDs when selecting subjects."""
    data = load_rows(
        "cais/mmlu", "all", split=split, revision="c30699e8356da336a370243923dbaf21066bb9fe",
    )
    selected = set(subjects or ())
    rows = []
    for i, row in enumerate(data):
        if selected and row["subject"] not in selected:
            continue
        options = "\n".join(f"{label}. {choice}" for label, choice in zip("ABCD", row["choices"], strict=True))
        rows.append(Problem(
            eval_index=i, source_id=f"mmlu/{split}/{i}", subject=row["subject"],
            question=f"{row['question']}\n\n{options}", gold_answer="ABCD"[row["answer"]],
        ))
    missing = selected.difference(row["subject"] for row in rows)
    if missing:
        raise ValueError(f"Unknown MMLU subjects in {split}: {sorted(missing)}")
    return rows
