"""Ordered batched sampling on a Torch worker."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from itertools import batched
from typing import TYPE_CHECKING, cast

import torch
from torch.nn import functional as F
from transformers import (
    GenerationConfig, PreTrainedModel, TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
)

from ..backend import Rollout, SamplingParams


if TYPE_CHECKING:
    from peft import PeftModel


class TorchSampler:
    def __init__(self, model: PreTrainedModel | PeftModel, sampling_batch_size: int = 16) -> None:
        self.model = model.eval()
        self.sampling_batch_size = sampling_batch_size
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def sample(
        self, prompts: Sequence[list[int]], count: int, params: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        if count < 1 or params.max_tokens < 1 or any(not prompt for prompt in prompts):
            raise ValueError("Use nonempty prompts and positive sample counts and token budgets.")
        model_config = cast(GenerationConfig, self.model.generation_config)
        eos = model_config.eos_token_id
        stops = params.stop_tokens or ((eos,) if isinstance(eos, int) else tuple(eos or ()))
        do_sample = params.temperature > 0
        pad = model_config.pad_token_id
        if pad is None:
            pad = next(iter(stops), 0)
        config = GenerationConfig(
            max_new_tokens=params.max_tokens,
            do_sample=do_sample,
            num_beams=1,
            top_k=0 if do_sample else None,
            eos_token_id=list(stops) or None,
            pad_token_id=pad,
            bos_token_id=model_config.bos_token_id,
            return_dict_in_generate=True,
        )

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices) if params.seed is not None else nullcontext():
            if params.seed is not None:
                torch.manual_seed(params.seed)
            draws = (prompt for prompt in prompts for _ in range(count))
            rollouts = [
                rollout
                for batch in batched(draws, self.sampling_batch_size)
                for rollout in self._draw_batch(batch, config, params, pad, frozenset(stops))
            ]
        return list(batched(rollouts, count)) if rollouts else []

    def _draw_batch(
        self, prompts: Sequence[list[int]], config: GenerationConfig,
        params: SamplingParams, pad: int, stops: frozenset[int],
    ) -> list[Rollout]:
        width = max(map(len, prompts))
        ids = torch.tensor([[pad] * (width - len(prompt)) + prompt for prompt in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in prompts], device=self.device)
        # Keep one vocabulary slice at a time, even on long reasoning runs.
        scores = _SampleScores()
        # Built-in sampling filters run after custom processors. Apply them
        # explicitly so the recorded distribution matches the actual draw.
        processors = []
        if config.do_sample:
            processors.append(TemperatureLogitsWarper(float(params.temperature)))
            if params.top_k > 0:
                processors.append(TopKLogitsWarper(params.top_k))
            if params.top_p < 1:
                processors.append(TopPLogitsWarper(params.top_p))
            processors.append(scores)
        # PEFT forwards generation dynamically to the wrapped causal model.
        generate = cast(Callable, self.model.generate)
        result = generate(
            input_ids=ids, attention_mask=mask, generation_config=config,
            logits_processor=processors,
        )
        generated = result.sequences[:, width:]
        if config.do_sample:
            scores.record(generated[:, -1])
            values = torch.stack(scores.values, dim=1).tolist()
        else:
            values = [[0.0] * generated.shape[1] for _ in prompts]
        rollouts = []
        for tokens, logprobs in zip(generated.tolist(), values, strict=True):
            stop = next((i for i, token in enumerate(tokens) if token in stops), None)
            length = len(tokens) if stop is None else stop + 1
            rollouts.append(Rollout(tokens[:length], logprobs[:length], "length" if stop is None else "stop"))
        return rollouts


class _SampleScores:
    """Collect the selected token's log probability once the next input is known."""

    def __init__(self):
        self.previous: torch.Tensor | None = None
        self.values: list[torch.Tensor] = []

    def record(self, tokens):
        assert self.previous is not None
        self.values.append(F.log_softmax(self.previous.float(), dim=-1).gather(1, tokens[:, None]).squeeze(1))

    def __call__(self, input_ids, scores):
        if self.previous is not None:
            self.record(input_ids[:, -1])
        self.previous = scores
        return scores
