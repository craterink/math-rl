"""Detect visible signs of unstable generation in fixed token windows."""

from collections.abc import Callable
from dataclasses import dataclass
from unicodedata import name


@dataclass(frozen=True)
class DivergenceSignals:
    script_drift_token: int | None
    repetition_token: int | None
    foreign_letter_ratios: list[float]


def detect_divergence(tokens: list[int], decode: Callable[[list[int]], str]) -> DivergenceSignals:
    """Record the end of the first window flagged for script drift or extreme repetition."""
    drift = repetition = None
    ratios = []
    # Nonoverlapping 512-token windows, including the last partial window.
    for offset in range(0, len(tokens), 512):
        window = tokens[offset:offset + 512]
        end = offset + len(window)
        letters = [char for char in decode(window) if char.isalpha()]
        foreign = sum(
            not char.isascii() and not any(script in name(char, "") for script in ("LATIN", "GREEK", "MATHEMATICAL"))
            for char in letters
        )
        # Ignore small letter counts; mathematical symbols and Latin/Greek letters are expected.
        ratio = foreign / len(letters) if len(letters) >= 100 else 0.0
        ratios.append(round(ratio, 4))
        if ratio >= .2 and drift is None:
            drift = end

        # Fewer than 25% distinct overlapping eight-token sequences indicates extreme repetition.
        if len(window) >= 256 and repetition is None:
            ngrams = {tuple(window[index:index + 8]) for index in range(len(window) - 7)}
            if len(ngrams) / (len(window) - 7) < .25:
                repetition = end

    return DivergenceSignals(drift, repetition, ratios)
