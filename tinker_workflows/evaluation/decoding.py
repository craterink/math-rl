"""Decode the visible text of a model response."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


def make_response_decoder(
    tokenizer: PreTrainedTokenizerBase,
    *,
    response_start: str | None = None,
    response_end: str | None = None,
) -> Callable[[list[int]], str]:
    """Decode completions and require the start marker when configured."""
    skip_special_tokens = not (response_start or response_end)

    def decode(tokens: list[int]) -> str:
        text = tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)
        if response_start:
            _, marker, text = text.rpartition(response_start)
            if not marker:
                return ""
        if response_end:
            text = text.partition(response_end)[0]
        return text

    return decode
