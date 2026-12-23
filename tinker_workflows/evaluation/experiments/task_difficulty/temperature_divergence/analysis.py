"""Compare temperature outcomes before and after baseline length matching."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np

from .baselines import LengthResult
from .matching import COMPARISONS, Comparison, match_lengths, median_thinking_lengths
from .schema import TemperatureResult


Outcome = Callable[[TemperatureResult], bool]


@dataclass(frozen=True)
class MatchedComparison:
    comparison: Comparison
    left: tuple[int, ...]
    right: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]

    @property
    def matched(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        return tuple(a for a, _ in self.pairs), tuple(b for _, b in self.pairs)


def compare_panels(
    rows: Sequence[TemperatureResult], baselines: Sequence[LengthResult], *, tolerance: float = .05,
) -> list[MatchedComparison]:
    groups = {row.eval_index: row.group for row in rows}
    lengths = median_thinking_lengths(baselines)
    results = []
    for comparison in COMPARISONS:
        left, right = (
            tuple(index for index, group in groups.items() if group in labels)
            for labels in (comparison.left_groups, comparison.right_groups)
        )
        pairs = match_lengths(left, right, lengths, tolerance=tolerance)
        results.append(MatchedComparison(comparison, left, right, pairs))
    return results


def outcome_matrix(
    rows: Sequence[TemperatureResult], ids: Sequence[int], temperatures: Sequence[float], outcome: Outcome,
) -> np.ndarray:
    """One row per question and one column per paired temperature."""
    lookup = {(row.eval_index, row.temperature): row for row in rows}
    return np.array([[outcome(lookup[index, temperature]) for temperature in temperatures] for index in ids], dtype=float)


def paired_difference(
    rows: Sequence[TemperatureResult], pairs: Sequence[tuple[int, int]],
    temperatures: Sequence[float], outcome: Outcome, *, seed: int = 144,
    bootstrap_draws: int = 10_000,
) -> tuple[float, float, float]:
    """Mean right-minus-left outcome difference with a paired question bootstrap interval."""
    left, right = zip(*pairs)
    differences = (
        outcome_matrix(rows, right, temperatures, outcome)
        - outcome_matrix(rows, left, temperatures, outcome)
    ).mean(axis=1)
    bootstrap = np.random.default_rng(seed).choice(differences, (bootstrap_draws, len(pairs))).mean(axis=1)
    low, high = np.percentile(bootstrap, [2.5, 97.5])
    return float(differences.mean()), float(low), float(high)


def reference_surprisal(rows: Sequence[TemperatureResult], ids: Sequence[int]) -> float | None:
    """Median mean thinking surprisal on the held-out T=1 traces."""
    by_id = {row.eval_index: row.thinking_surprisal for row in rows if row.temperature == 1.0}
    values = [by_id.get(index) for index in ids]
    available = [value for value in values if value is not None]
    return median(available) if len(available) == len(ids) and available else None
