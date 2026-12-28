"""Pass rates and calibration utilities."""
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
