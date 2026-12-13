"""Question-weighted pass@k for equally sized groups of attempts."""
from math import comb
from statistics import mean


def pass_at_k(correct_counts, n, k):
    if not 1 <= k <= n:
        raise ValueError("Expected 1 <= k <= n")
    return mean(1 - comb(n - c, k) / comb(n, k) for c in correct_counts)
