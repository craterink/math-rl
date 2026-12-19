"""Seeded holdouts with question and counterfactual group isolation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import random

from .problem import Problem


def _overlaps(rows: Iterable[Problem], held_out: Sequence[Problem]) -> Iterable[tuple[Problem, bool]]:
    questions = {row["question"] for row in held_out}
    groups = {row["group_id"] for row in held_out if "group_id" in row}
    for row in rows:
        yield row, row["question"] in questions or ("group_id" in row and row["group_id"] in groups)


def exclude_held_out(rows: Iterable[Problem], held_out: Sequence[Problem]) -> list[Problem]:
    return [row for row, overlap in _overlaps(rows, held_out) if not overlap]


def validate_disjoint(train: Iterable[Problem], held_out: Sequence[Problem]) -> None:
    if any(overlap for _, overlap in _overlaps(train, held_out)):
        raise ValueError("Training and held-out questions and groups must be disjoint.")


def split_problems(
    problems: Sequence[Problem], *, eval_examples: int, seed: int, evaluation: Sequence[Problem] | None = None,
) -> tuple[list[Problem], list[Problem]]:
    """Reserve whole groups, scoring at most eval_examples distinct questions.

    A partially scored group's remaining members are excluded from training.
    A supplied evaluation set is reserved in full and must already be disjoint.
    """
    if eval_examples < 1:
        raise ValueError("eval_examples must be positive")
    rng = random.Random(seed)
    train = list(problems)
    rng.shuffle(train)
    if evaluation is not None:
        validate_disjoint(train, evaluation)
        candidates = list(evaluation)
        rng.shuffle(candidates)
    else:
        candidates = train

    groups: dict[tuple[str, str], list[Problem]] = {}
    for row in candidates:
        key = ("group", row["group_id"]) if "group_id" in row else ("question", row["question"])
        groups.setdefault(key, []).append(row)

    held_out: list[Problem] = []
    seen: set[str] = set()
    for group in groups.values():
        for row in group:
            if row["question"] not in seen:
                seen.add(row["question"])
                held_out.append(row)
            if len(held_out) == eval_examples:
                if evaluation is None:
                    train = exclude_held_out(train, held_out)
                return train, held_out
    raise ValueError("Requested more held-out questions than the dataset contains.")
