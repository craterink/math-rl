"""LoRA policy sampling and importance-sampling updates on a Torch worker."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from itertools import batched

import torch
from torch.nn import functional as F
from transformers import GenerationConfig, PreTrainedModel

from .backend import Rollout, SamplingParams, TrainingExample


class TorchPolicy:
    def __init__(self, model: PreTrainedModel, optimizer: torch.optim.Optimizer, sampling_batch_size: int = 16) -> None:
        self.model = model.eval()
        self.optimizer = optimizer
        self.sampling_batch_size = sampling_batch_size
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def sample(
        self, prompts: Sequence[list[int]], count: int, params: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        model_config = self.model.generation_config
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
            top_k=max(0, params.top_k) if do_sample else 0,
            top_p=params.top_p if do_sample else 1.0,
            temperature=params.temperature if do_sample else 1.0,
            eos_token_id=list(stops) or None,
            pad_token_id=pad,
            bos_token_id=model_config.bos_token_id,
            return_dict_in_generate=True,
            output_scores=do_sample,
        )

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices) if params.seed is not None else nullcontext():
            if params.seed is not None:
                torch.manual_seed(params.seed)
            draws = (prompt for prompt in prompts for _ in range(count))
            rollouts = [
                rollout
                for batch in batched(draws, self.sampling_batch_size)
                for rollout in self._draw_batch(batch, config, pad, frozenset(stops))
            ]
        return list(batched(rollouts, count)) if rollouts else []

    def _draw_batch(
        self, prompts: Sequence[list[int]], config: GenerationConfig, pad: int, stops: frozenset[int],
    ) -> list[Rollout]:
        width = max(map(len, prompts))
        ids = torch.tensor([[pad] * (width - len(prompt)) + prompt for prompt in prompts], device=self.device)
        mask = torch.tensor([[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in prompts], device=self.device)
        result = self.model.generate(input_ids=ids, attention_mask=mask, generation_config=config)
        generated = result.sequences[:, width:]
        if config.do_sample:
            # Gather sampled logprobs per step to avoid stacking the full vocab scores.
            scores = torch.stack([
                F.log_softmax(logits.float(), dim=-1).gather(-1, generated[:, i:i + 1]).squeeze(-1)
                for i, logits in enumerate(result.scores)
            ], dim=1).tolist()
        else:
            scores = [[0.0] * generated.shape[1] for _ in prompts]
        rollouts = []
        for tokens, logprobs in zip(generated.tolist(), scores, strict=True):
            stop = next((i for i, token in enumerate(tokens) if token in stops), None)
            length = len(tokens) if stop is None else stop + 1
            rollouts.append(Rollout(tokens[:length], logprobs[:length], "length" if stop is None else "stop"))
        return rollouts

    def backward(self, examples: Sequence[TrainingExample]) -> dict[str, float]:
        count = sum(len(example.rollout.tokens) for example in examples)
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        for example in examples:
            ids = torch.tensor([example.prompt + example.rollout.tokens], device=self.device, dtype=torch.long)
            first = len(example.prompt) - 1
            logits = self.model(input_ids=ids[:, :-1], use_cache=False).logits[0, first:].float()
            targets = ids[0, first + 1:]
            current = F.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
            sampled = torch.tensor(example.rollout.logprobs, device=self.device, dtype=torch.float32)
            advantages = torch.tensor(example.advantages, device=self.device, dtype=torch.float32)
            loss = -(torch.exp(current - sampled) * advantages).sum()
            (loss / count).backward()
            total += loss.detach()
        return {"loss:sum": float(total)}

    def step(self) -> None:
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
