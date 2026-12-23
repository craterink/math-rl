"""Summarize comparable completion and forced-answer measurements."""
from collections import defaultdict
from collections.abc import Sequence
from statistics import mean, median

from .schema import ComputeResult


def summarize(rows: Sequence[ComputeResult]) -> dict[str, tuple[list[int], list[float], float | None, float | None]]:
    groups: dict[str, list[ComputeResult]] = defaultdict(list)
    for row in rows:
        groups[row.group].append(row)
    summary = {}
    for group, records in groups.items():
        budgets = [probe.budget for probe in records[0].probes]
        if len({(row.eval_index, row.draw) for row in records}) != len(records):
            raise ValueError(f"Duplicate draws for {group}")
        if any([probe.budget for probe in row.probes] != budgets for row in records):
            raise ValueError(f"Inconsistent probe budgets for {group}")
        accuracy = [mean(row.probes[index].correct for row in records) for index in range(len(budgets))]
        per_question: dict[int, list[ComputeResult]] = defaultdict(list)
        for row in records:
            if row.correct and not row.capped:
                per_question[row.eval_index].append(row)
        length = median(median(row.completion_tokens for row in draws) for draws in per_question.values()) if per_question else None
        surprisal = median(median(row.thinking_surprisal for row in draws) for draws in per_question.values()) if per_question else None
        summary[group] = (budgets, accuracy, length, surprisal)
    return summary
