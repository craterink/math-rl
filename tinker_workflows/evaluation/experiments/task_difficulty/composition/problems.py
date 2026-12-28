"""Compose genuine math questions and sum their independently computed answers."""
from dataclasses import replace
from random import Random
import re

from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.problem import FreeResponseProblem


def composition_sources(dataset: str) -> dict[int, FreeResponseProblem]:
    rows = load_benchmark(dataset, level=1 if dataset == "math500" else None)
    sources = {}
    # Keep only integer answers, stripping GSM8K thousands separators.
    # Store them as text until compose() converts them to integers for the sum.
    for row in rows:
        if not isinstance(row, FreeResponseProblem):
            continue
        gold = row.gold_answer.strip()
        if dataset == "gsm8k":
            if row.eval_index == 1042:  # The reference solution miscalculates the third race loss.
                continue
            gold = gold.replace(",", "")
        if not re.fullmatch(r"[+-]?\d+", gold):
            continue
        sources[row.eval_index] = replace(row, gold_answer=gold)
    return sources


def compose(sources: list[FreeResponseProblem]) -> FreeResponseProblem:
    if not sources:
        raise ValueError("Expected at least one source problem")
    if len({row.eval_index for row in sources}) != len(sources):
        raise ValueError("A composition cannot repeat a source problem")
    if len(sources) == 1:
        return sources[0]
    introduction = ("Solve each of the following independent math problems. Each has an integer numerical answer. "
                    "Return the sum of all their numerical answers.")
    questions = "\n\n".join(f"Problem {i}: {row.question}" for i, row in enumerate(sources, 1))
    gold = sum(int(row.gold_answer) for row in sources)
    return FreeResponseProblem(
        eval_index=sources[0].eval_index, question=f"{introduction}\n\n{questions}\n\nWhat is the sum? Box only that final sum.",
        gold_answer=str(gold), extra_fields={"component_ids": [row.eval_index for row in sources]},
    )


def math_panel(sources: dict[int, FreeResponseProblem], anchors: list[int], *, width: int, seed: int) -> list[list[int]]:
    """Keep the arithmetic L1 anchors; balance reuse of the remaining integer-answer questions."""
    extras = sorted(set(sources) - set(anchors))
    if width > len(extras) + 1 or not set(anchors) <= set(sources):
        raise ValueError("Insufficient eligible L1 components")
    Random(seed).shuffle(extras)
    return [[anchor, *(extras[(j * 5 + k) % len(extras)] for k in range(width - 1))]
            for j, anchor in enumerate(anchors)]


def gsm8k_panels(sources: dict[int, FreeResponseProblem], *, width: int, pilot_count: int,
                 study_count: int, seed: int) -> tuple[list[list[int]], list[list[int]]]:
    """Use disjoint source pools for calibration and study, balancing reuse within each pool."""
    ids = sorted(sources)
    Random(seed).shuffle(ids)
    split = round(len(ids) * pilot_count / (pilot_count + study_count))
    pilot, study = ids[:split], ids[split:]

    def groups(pool: list[int], count: int) -> list[list[int]]:
        if len(pool) < max(width, count):
            raise ValueError("Insufficient eligible GSM8K sources")
        anchors, extras = pool[:count], pool[count:]
        if len(extras) < width - 1:
            raise ValueError("Insufficient non-anchor GSM8K sources")
        return [[anchor, *(extras[(j * (width - 1) + k) % len(extras)] for k in range(width - 1))]
                for j, anchor in enumerate(anchors)]

    return groups(pilot, pilot_count), groups(study, study_count)
