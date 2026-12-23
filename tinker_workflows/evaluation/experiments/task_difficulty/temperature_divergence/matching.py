"""Pair problems by independent baseline thinking lengths."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import inf, log
from statistics import median

from .baselines import LengthResult


@dataclass(frozen=True)
class Comparison:
    title: str
    left_label: str
    right_label: str
    left_groups: tuple[str, ...]
    right_groups: tuple[str, ...]


COMPARISONS = (
    Comparison("Within MATH", "L1–2", "L4–5", ("L1", "L2"), ("L4", "L5")),
    Comparison("Across benchmarks", "MATH L3–5", "AIME + HMMT", ("L3", "L4", "L5"), ("AIME", "HMMT")),
)


def median_thinking_lengths(rows: Sequence[LengthResult], draws: int = 3) -> dict[int, float]:
    """Estimate median length when a majority of independent thinking traces finish."""
    by_problem: dict[int, list[LengthResult]] = defaultdict(list)
    for row in rows:
        by_problem[row.eval_index].append(row)
    lengths = {}
    for index, samples in by_problem.items():
        if len({sample.draw for sample in samples}) != draws or len(samples) != draws:
            continue
        # Censored traces rank after every finished trace.
        length = median(inf if sample.censored else sample.thinking_tokens for sample in samples)
        if 0 < length < inf:
            lengths[index] = float(length)
    return lengths


def match_lengths(
    left: Sequence[int], right: Sequence[int], lengths: Mapping[int, float], *, tolerance: float = .05,
) -> tuple[tuple[int, int], ...]:
    """Maximize nonoverlapping pair count, then minimize total log length difference."""
    x, y = (
        sorted((index for index in ids if index in lengths), key=lambda index: (lengths[index], index))
        for ids in (left, right)
    )

    # Match in length order. At each position, skip either item or pair both.
    @lru_cache(None)
    def best(i: int, j: int) -> tuple[int, float, tuple[tuple[int, int], ...]]:
        if i == 0 or j == 0:
            return 0, 0., ()
        a, b = x[i - 1], y[j - 1]
        result = max(best(i - 1, j), best(i, j - 1))
        ratio = max(lengths[a], lengths[b]) / min(lengths[a], lengths[b])
        if ratio <= 1 + tolerance:
            count, score, pairs = best(i - 1, j - 1)
            result = max(result, (count + 1, score - log(ratio), pairs + ((a, b),)))
        return result

    return best(len(x), len(y))[2]
