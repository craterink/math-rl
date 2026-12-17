"""LoRA policy sampling and importance-sampling updates on a Torch worker."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext

import torch
from torch.nn import functional as F
from transformers import GenerationConfig, PreTrainedModel

from .backend import Rollout, SamplingParams, TrainingExample


class TorchPolicy:
    def __init__(self, model: PreTrainedModel, optimizer: torch.optim.Optimizer) -> None:
        self.model = model.eval()
        self.optimizer = optimizer
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def sample(
        self, prompts: Sequence[list[int]], count: int, params: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        model_config = self.model.generation_config
        eos = model_config.eos_token_id
        stops = params.stop_tokens or ((eos,) if isinstance(eos, int) else tuple(eos or ()))
        config = GenerationConfig(
            max_new_tokens=params.max_tokens,
            do_sample=params.temperature > 0,
            num_beams=1,
            top_k=0,
            top_p=1.0,
            eos_token_id=list(stops) or None,
            pad_token_id=model_config.pad_token_id if model_config.pad_token_id is not None else next(iter(stops), None),
            bos_token_id=model_config.bos_token_id,
            return_dict_in_generate=True,
            output_scores=True,
        )
        if config.do_sample:
            config.temperature = params.temperature

        devices = [self.device] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices) if params.seed is not None else nullcontext():
            if params.seed is not None:
                torch.manual_seed(params.seed)
            return [tuple(self._draw(prompt, config, stops) for _ in range(count)) for prompt in prompts]

    def _draw(self, prompt: list[int], config: GenerationConfig, stops: tuple[int, ...]) -> Rollout:
        ids = torch.tensor([prompt], device=self.device, dtype=torch.long)
        result = self.model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids),
            generation_config=config,
        )
        completion = result.sequences[0, len(prompt):].tolist()
        if config.do_sample:
            scores = self.model.compute_transition_scores(
                result.sequences, result.scores, normalize_logits=True,
            )[0].tolist()
        else:
            scores = [0.0] * len(completion)
        stop_reason = "stop" if completion and completion[-1] in stops else "length"
        return Rollout(completion, scores, stop_reason)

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
