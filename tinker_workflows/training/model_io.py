"""Tokenizer and completion decoding settings for Tinker chat rollouts."""

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TOKENIZER = DEFAULT_MODEL.split(":", 1)[0]
DEFAULT_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
DEFAULT_MARKERS = ("<|content_text|>", "<|end_message|>")
DEFAULT_ROLLOUT = (DEFAULT_MODEL, DEFAULT_TOKENIZER, DEFAULT_REVISION, *DEFAULT_MARKERS)


def decode_response(tokenizer, tokens, *, start, end):
    """Decode a completion, optionally isolating its answer channel."""
    text = tokenizer.decode(tokens, skip_special_tokens=not (start or end))
    if start:
        text = text.rpartition(start)[2]
    if end:
        text = text.split(end, 1)[0]
    return text
