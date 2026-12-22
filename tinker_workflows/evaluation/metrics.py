"""Answer accuracy and reasoning-budget metrics."""
from collections.abc import Sequence
from math import comb
from statistics import mean


def pass_at_k(correct_counts, n, k):
    if not 1 <= k <= n:
        raise ValueError("Expected 1 <= k <= n")
    return mean(1 - comb(n - c, k) / comb(n, k) for c in correct_counts)


def monotone_fit(values: Sequence[float]) -> list[float]:
    """Fit a nondecreasing sequence with the pool-adjacent-violators algorithm."""
    blocks: list[tuple[float, int]] = []
    for value in values:
        blocks.append((value, 1))
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            right, right_count = blocks.pop()
            left, left_count = blocks.pop()
            count = left_count + right_count
            blocks.append(((left * left_count + right * right_count) / count, count))
    return [value for value, count in blocks for _ in range(count)]


def tokens_to_fraction_accuracy(
    budgets: Sequence[int], observed: Sequence[float], *, fraction: float,
) -> float | None:
    """Estimate the budget reaching a fraction of terminal observed accuracy.

    Fit a monotone curve, then interpolate in token space when the lower
    budget is zero and in log-token space otherwise.
    """
    if len(budgets) != len(observed) or not budgets:
        raise ValueError("Expected a nonempty accuracy observation for each budget")
    if budgets[0] < 0 or any(a >= b for a, b in zip(budgets, budgets[1:])):
        raise ValueError("Expected nonnegative, increasing budgets")
    if not 0 < fraction <= 1:
        raise ValueError("Expected a fraction in (0, 1]")
    if not observed[-1]:
        return None
    target = fraction * observed[-1]
    fitted = monotone_fit(observed)
    if fitted[0] >= target:
        return float(budgets[0])
    for index in range(1, len(budgets)):
        if fitted[index] >= target:
            ratio = (target - fitted[index - 1]) / (fitted[index] - fitted[index - 1])
            lower, upper = budgets[index - 1:index + 1]
            return upper * ratio if lower == 0 else lower * (upper / lower) ** ratio
    return None
