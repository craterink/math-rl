"""Ordered batched sampling on a Torch worker."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from transformers import LogitsProcessor
from torch.nn import functional as F
from transformers import (
    GenerationConfig, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
)

from ..backend import Rollout, SamplingParams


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


class _SampleScores:
    """Keep one vocabulary slice until the corresponding token has been drawn."""

    def __init__(self) -> None:
        self.previous: torch.Tensor | None = None
        self.values: list[torch.Tensor] = []

    def _record(self, tokens: torch.Tensor) -> None:
        assert self.previous is not None
        logprobs = F.log_softmax(self.previous.float(), dim=-1)
        self.values.append(logprobs.gather(1, tokens[:, None]).squeeze(1))

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        # Generation calls processors before drawing. The previous draw is
        # therefore the last input token on the next call.
        if self.previous is not None:
            self._record(input_ids[:, -1])
        self.previous = scores
        return scores

    def finish(self, last_tokens: torch.Tensor) -> list[list[float]]:
        # The last draw has no subsequent processor call.
        self._record(last_tokens)
        return torch.stack(self.values, dim=1).tolist()


def _generation_config(model: GenerationConfig, params: SamplingParams) -> GenerationConfig:
    eos = model.eos_token_id
    stops = params.stop_tokens or ((eos,) if isinstance(eos, int) else tuple(eos or ()))
    pad = model.pad_token_id
    if pad is None:
        pad = next(iter(stops), 0)
    return GenerationConfig(
        max_new_tokens=params.max_tokens,
        do_sample=params.temperature > 0,
        # Disable the library's default top-k. We apply filters before recording scores.
        top_k=0 if params.temperature > 0 else None,
        eos_token_id=list(stops) or None,
        pad_token_id=pad,
        bos_token_id=model.bos_token_id,
        return_dict_in_generate=True,
    )


def _processors(params: SamplingParams, scores: _SampleScores):
    if params.temperature == 0:
        return []
    processors: list[LogitsProcessor] = [TemperatureLogitsWarper(float(params.temperature))]
    if params.top_k > 0:
        processors.append(TopKLogitsWarper(params.top_k))
    if params.top_p < 1:
        processors.append(TopPLogitsWarper(params.top_p))
    # The recorded probabilities must reflect the distribution used to draw.
    return [*processors, scores]
