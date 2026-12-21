"""Modal transport for one in-memory policy per run."""

from typing import TYPE_CHECKING, cast

import modal

if TYPE_CHECKING:
    from .adapter import TorchAdapter

from ..backend import Rollout, SamplingParams
from ..configs import ModalLoRABackendConfig
from ..rl_loss import RLUpdate
from ..supervised_loss import SupervisedUpdate
from .checkpoints import ROOT, VOLUME, Checkpoint

app = modal.App("math-rl-policy")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1", "transformers==5.27.1", "peft==0.18.1", "jinja2>=3.1,<4",
        "tinker==0.43.0", "math-verify==0.9.0",
    )
    .add_local_python_source("tinker_workflows")
)


@app.cls(image=image, gpu="L40S", max_containers=1, scaledown_window=600,
         timeout=3600, volumes={str(ROOT): volume})
class PolicyWorker:
    run_id: str = modal.parameter()

    @modal.method()
    def initialize(self, source: str | Checkpoint | ModalLoRABackendConfig, concurrency: int) -> str:
        import torch
        from transformers import AutoModelForCausalLM

        from .adapter import TorchAdapter
        from .sampling import TorchSampler

        if hasattr(self, "policy"):
            raise RuntimeError("This worker is already initialized.")
        if isinstance(source, Checkpoint):
            model = source.load(dtype=torch.bfloat16)
            model_id = model.peft_config["default"].base_model_name_or_path
            if not model_id:
                raise ValueError("Missing checkpoint base model.")
            self.policy = TorchSampler(model.to("cuda"), concurrency)
        else:
            model_id = source if isinstance(source, str) else source.model
            base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
            self.policy = TorchSampler(base, concurrency) if isinstance(source, str) else TorchAdapter(base, source)
        self.version = 0
        self.pending = False
        return model_id

    def _check(self, version: int) -> None:
        if not hasattr(self, "policy"):
            raise RuntimeError("Modal worker lost its resident policy. Reopen the backend.")
        if self.version != version:
            raise ValueError("Stale policy revision.")

    def _adapter(self, version: int) -> "TorchAdapter":
        self._check(version)
        from .adapter import TorchAdapter

        if not isinstance(self.policy, TorchAdapter):
            raise RuntimeError("A fixed sampler cannot train or publish checkpoints.")
        return self.policy

    @modal.method()
    def sample(self, version: int, prompts: list[list[int]], count: int,
               parameters: SamplingParams) -> list[tuple[Rollout, ...]]:
        self._check(version)
        return self.policy.sample(prompts, count, parameters)

    @modal.method()
    def backward(self, version: int, request: RLUpdate | SupervisedUpdate) -> dict[str, float]:
        adapter = self._adapter(version)
        if self.pending:
            raise RuntimeError("An optimizer step is already pending.")
        metrics = adapter.backward(request)
        self.pending = True
        return metrics

    @modal.method()
    def finish(self, version: int, apply: bool) -> int:
        adapter = self._adapter(version)
        if not self.pending:
            raise RuntimeError("No pending gradients.")
        adapter.finish(apply)
        self.pending = False
        if apply:
            self.version += 1
        return self.version

    @modal.method()
    def save(self, version: int, name: str) -> str:
        adapter = self._adapter(version)
        ref = Checkpoint(self.run_id, name)
        from peft import PeftModel
        ref.save(cast(PeftModel, adapter.model))
        volume.commit()
        return ref.uri
