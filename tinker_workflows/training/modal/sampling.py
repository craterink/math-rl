"""Ordered batched sampling on a Torch worker."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ..backend import Rollout


def _left_pad(prompts: Sequence[list[int]], pad: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Align the last prompt token in every row so generation starts in one column."""
    width = max(map(len, prompts))
    ids = [[pad] * (width - len(prompt)) + prompt for prompt in prompts]
    # A real prompt token can have the same ID as padding.
    mask = [[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in prompts]
    return torch.tensor(ids, device=device), torch.tensor(mask, device=device)


def _rollout(tokens: list[int], logprobs: list[float], stops: frozenset[int]) -> Rollout:
    """Keep the first stop token and discard padding generated while other rows finish."""
    for index, token in enumerate(tokens):
        if token in stops:
            return Rollout(tokens[:index + 1], logprobs[:index + 1], "stop")
    return Rollout(tokens, logprobs, "length")
