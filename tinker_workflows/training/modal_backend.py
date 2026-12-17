"""Run a synchronous LoRA training policy on one Modal GPU worker."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import modal

from .backend import AfterLoss, PolicyRef, Rollout, SamplingParams, TrainingExample, UpdateResult
from .configs import Target

VOLUME_NAME = "math-rl-adapters"
CHECKPOINTS = Path("/checkpoints")
app = modal.App("math-rl-training")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.9.1", "transformers==5.27.1", "peft==0.18.1", "jinja2>=3.1,<4", "tinker==0.43.0")
    .add_local_python_source("tinker_workflows")
)
MODULES: dict[Target, tuple[str, ...]] = {
    "attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "unembed": ("lm_head",),
}


@dataclass(frozen=True)
class ModalBackendConfig:
    model: str
    rank: int
    learning_rate: float
    targets: tuple[Target, ...]
    seed: int
    sampling_batch_size: int = 16


@app.cls(image=image, gpu="L40S", max_containers=1, scaledown_window=600,
         timeout=3600, volumes={str(CHECKPOINTS): volume})
class TrainingWorker:
    model_id: str = modal.parameter()
    rank: int = modal.parameter()
    learning_rate: str = modal.parameter()
    target_names: str = modal.parameter()
    seed: int = modal.parameter()
    run_id: str = modal.parameter()
    sampling_batch_size: int = modal.parameter(default=16)

    @modal.enter()
    def load_model(self) -> None:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM

        from .modal_policy import TorchPolicy

        torch.manual_seed(self.seed)
        base = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.bfloat16).to("cuda")
        names = {name.rsplit(".", 1)[-1] for name, _ in base.named_modules()}
        targets = self.target_names.split(",")
        if not set(targets) <= names:
            missing = ", ".join(sorted(set(targets) - names))
            raise ValueError(f"The model has no LoRA target modules named {missing}.")
        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=self.rank, lora_alpha=self.rank,
            lora_dropout=0.0, target_modules=targets,
        )
        model = get_peft_model(base, config)
        optimizer = torch.optim.AdamW(
            (param for param in model.parameters() if param.requires_grad), lr=float(self.learning_rate),
        )
        self._policy = TorchPolicy(model, optimizer, self.sampling_batch_size)
        self._worker_id = uuid4().hex
        self._version = 0
        self._pending = False

    @modal.method()
    def identity(self) -> str:
        return self._worker_id

    def _check_policy(self, worker_id: str, version: int) -> None:
        if worker_id != self._worker_id:
            raise RuntimeError("The Modal worker restarted and its in-memory optimizer state was lost.")
        if version != self._version:
            raise ValueError("This backend only uses its current policy version.")

    @modal.method()
    def sample(
        self, worker_id: str, version: int, prompts: list[list[int]], count: int, params: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        self._check_policy(worker_id, version)
        return self._policy.sample(prompts, count, params)

    @modal.method()
    def backward(
        self, worker_id: str, version: int, examples: list[TrainingExample],
    ) -> dict[str, float]:
        self._check_policy(worker_id, version)
        if self._pending:
            raise RuntimeError("Finish the pending optimizer step before starting another update.")
        metrics = self._policy.backward(examples)
        self._pending = True
        return metrics

    @modal.method()
    def step(self, worker_id: str, version: int, apply: bool) -> int:
        self._check_policy(worker_id, version)
        if not self._pending:
            raise RuntimeError("There are no pending gradients for this optimizer step.")
        if apply:
            self._policy.step()
            self._version += 1
        else:
            self._policy.optimizer.zero_grad(set_to_none=True)
        self._pending = False
        return self._version

    @modal.method()
    def save_checkpoint(self, worker_id: str, version: int, name: str) -> str:
        self._check_policy(worker_id, version)
        if not name or name in (".", "..") or Path(name).name != name:
            raise ValueError("Use a single checkpoint directory name.")
        run = CHECKPOINTS / self.run_id
        run.mkdir(exist_ok=True)
        target = run / name
        if target.exists():
            raise FileExistsError(target)
        with TemporaryDirectory(dir=run) as temporary:
            adapter = Path(temporary) / "adapter"
            self._policy.model.save_pretrained(adapter)
            adapter.rename(target)
        volume.commit()
        return f"{VOLUME_NAME}/{self.run_id}/{name}"


class ModalRLBackend:
    """Expose the resident worker through the synchronous RL backend protocol."""

    def __init__(self, worker: TrainingWorker, worker_id: str) -> None:
        self._worker = worker
        self._worker_id = worker_id
        self._policy = PolicyRef(0)

    @classmethod
    @asynccontextmanager
    async def open(cls, config: ModalBackendConfig) -> AsyncIterator["ModalRLBackend"]:
        targets = ",".join(sorted({module for target in config.targets for module in MODULES[target]}))
        async with app.run.aio():
            worker = TrainingWorker(
                model_id=config.model, rank=config.rank, learning_rate=str(config.learning_rate),
                target_names=targets, seed=config.seed, run_id=uuid4().hex, sampling_batch_size=config.sampling_batch_size,
            )
            yield cls(worker, await worker.identity.remote.aio())

    @property
    def current_policy(self) -> PolicyRef:
        return self._policy

    async def sample(
        self, policy: PolicyRef, prompts: Sequence[list[int]], *, count: int, parameters: SamplingParams,
    ) -> list[tuple[Rollout, ...]]:
        return await self._worker.sample.remote.aio(self._worker_id, policy.version, list(prompts), count, parameters)

    async def update(
        self, examples: Sequence[TrainingExample], *, after_loss: AfterLoss | None = None,
    ) -> UpdateResult:
        version = self._policy.version
        metrics = await self._worker.backward.remote.aio(self._worker_id, version, list(examples))
        loss = metrics["loss:sum"] / sum(len(example.rollout.tokens) for example in examples)
        try:
            if after_loss is not None:
                await after_loss(loss, metrics)
        except Exception:
            await self._worker.step.remote.aio(self._worker_id, version, False)
            raise
        version = await self._worker.step.remote.aio(self._worker_id, version, True)
        self._policy = PolicyRef(version)
        return UpdateResult(self._policy, loss)

    async def save_checkpoint(self, name: str) -> str:
        return await self._worker.save_checkpoint.remote.aio(self._worker_id, self._policy.version, name)
