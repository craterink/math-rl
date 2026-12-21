"""One resident LoRA adapter shared by generation and gradient updates."""

from __future__ import annotations

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from tinker.types import AdamParams
from transformers import PreTrainedModel

from ..configs import ModalLoRABackendConfig
from ..rl_loss import RLUpdate
from ..supervised_loss import SupervisedUpdate
from .objectives import cross_entropy, policy_loss
from .sampling import TorchSampler

MODULES = {
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "unembed": ("lm_head",),
}


class TorchAdapter(TorchSampler):
    def __init__(self, base: PreTrainedModel, config: ModalLoRABackendConfig):
        targets = {name for target in config.targets for name in MODULES[target]}
        missing = targets - {name.split(".")[-1] for name, _ in base.named_modules()}
        if missing:
            raise ValueError(f"Model is missing LoRA targets: {sorted(missing)}")
        torch.manual_seed(config.seed)
        adapter = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=config.rank, lora_alpha=config.rank,
            target_modules=sorted(targets), lora_dropout=0.0,
        )
        model = get_peft_model(base, adapter)
        assert isinstance(model, PeftModel)
        super().__init__(model, config.concurrency)
        params = config.optimizer.params
        assert isinstance(params, AdamParams)
        self.grad_clip_norm = params.grad_clip_norm
        self.optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=params.learning_rate, betas=(params.beta1, params.beta2),
            eps=params.eps, weight_decay=params.weight_decay,
        )

    def _logprobs(self, prompt, completion):
        if not prompt or not completion:
            raise ValueError("A training example needs both a prompt and a completion.")
        ids = torch.tensor([[*prompt, *completion]], device=self.device)
        logits = self.model(input_ids=ids[:, :-1], use_cache=False).logits
        scores = logits[0, len(prompt) - 1:].float().log_softmax(-1)
        return scores.gather(1, ids[0, len(prompt):, None]).squeeze(1)

    def backward(self, request: RLUpdate | SupervisedUpdate) -> dict[str, float]:
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        # Accumulate one sequence at a time without retaining a full batch graph.
        if isinstance(request, RLUpdate):
            for example in request.examples:
                current = self._logprobs(example.prompt, example.rollout.tokens)
                loss = policy_loss(request.loss, current, example)
                loss.backward()
                total += loss.detach()
        else:
            if request.loss != "cross_entropy":
                raise ValueError(f"Unsupported supervised loss: {request.loss}")
            for row in request.examples:
                loss = cross_entropy(self._logprobs(row.prompt, row.completion), row)
                loss.backward()
                total += loss.detach()
        if not total.isfinite():
            raise ValueError("Nonfinite training loss.")
        return {"loss:sum": total.item()}

    def finish(self, apply: bool) -> None:
        if apply:
            if self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
