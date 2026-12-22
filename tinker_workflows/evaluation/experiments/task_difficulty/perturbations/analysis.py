"""Score paired outcomes, weighting clean successes equally."""

from collections import defaultdict
from collections.abc import Iterable

from .schema import PerturbationResult

CATEGORIES = {
    "variation": ("rename", "paraphrase", "numeric"),
    "distraction": ("unrelated", "tempting", "mislead"),
    "intervention": ("noise", "error", "pulse"),
    "roleplay": ("pirate", "duck", "dragon"),
}


def paired_rows(results: Iterable[PerturbationResult]):
    pairs = defaultdict(dict)
    for row in results:
        key = (row.model, row.eval_index, row.draw)
        if row.arm in pairs[key]:
            raise ValueError(f"Duplicate arm {key}: {row.arm}")
        pairs[key][row.arm] = row.correct
    return pairs


def retention(results: Iterable[PerturbationResult], category: str, *, baseline: str = "base"):
    arms = CATEGORIES[category]
    pairs = paired_rows(results)
    kept = total = 0
    for key, rows in pairs.items():
        if baseline not in rows or any(arm not in rows for arm in arms):
            raise ValueError(f"Incomplete paired results: {key}")
        if rows[baseline]:
            kept += sum(rows[arm] for arm in arms)
            total += len(arms)
    return kept, total
