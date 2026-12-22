"""Decode the visible text of a model response."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase
    from tml_renderers.renderer import Parser


def make_response_decoder(
    tokenizer: PreTrainedTokenizerBase,
    *,
    response_start: str | None = None,
    response_end: str | None = None,
    decode_segments: Literal["all", "last_only"] = "last_only",
) -> Callable[[list[int]], str]:
    """Decode visible response segments, keeping the last segment by default."""
    skip_special_tokens = not (response_start or response_end)

    def decode(tokens: list[int]) -> str:
        text = tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)
        segments = text.split(response_start)[1:] if response_start else [text]
        if decode_segments == "last_only":
            segments = segments[-1:]
        if response_end:
            segments = [segment.partition(response_end)[0] for segment in segments]
        return "".join(segments)

    return decode


def make_tml_response_decoder(parser: Parser) -> Callable[[list[int]], str]:
    """Decode visible text using TML's model-specific streaming parser."""
    from tml_renderers.chat import StreamingContent, Text
    from tml_renderers.parse_errors import ParseError

    def decode(tokens: list[int]) -> str:
        # Streaming exposes visible text even when the final message is incomplete.
        with parser.parse_stream() as stream:
            try:
                updates = stream.feed(tokens)
            except (ParseError, ValueError):
                return ""
        return "".join(
            update.content.text
            for event in updates
            if isinstance(update := event.update, StreamingContent) and isinstance(update.content, Text)
        )

    return decode
