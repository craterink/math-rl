"""One fixed model per Modal worker."""

import modal

from ..backend import Rollout, SamplingParams
from .checkpoints import Checkpoint

app = modal.App("math-rl-sampling")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.9.1", "transformers==5.27.1", "peft==0.18.1", "jinja2>=3.1,<4",
        "tinker==0.43.0", "math-verify==0.9.0",
    )
    .add_local_python_source("tinker_workflows")
)


@app.cls(image=image, gpu="L40S", max_containers=1, timeout=3600)
class SamplingWorker:
    source: str = modal.parameter()
    batch_size: int = modal.parameter()

    @modal.enter()
    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM

        from .sampling import TorchSampler

        if self.source.startswith("modal://"):
            model = Checkpoint.parse(self.source).load(dtype=torch.bfloat16)
            self.base_model = model.peft_config["default"].base_model_name_or_path
            self.sampler = TorchSampler(model.to("cuda"), self.batch_size)
        else:
            self.base_model = self.source
            base = AutoModelForCausalLM.from_pretrained(self.source, dtype=torch.bfloat16, device_map="cuda")
            self.sampler = TorchSampler(base, self.batch_size)

    @modal.method()
    def model_id(self) -> str:
        if not self.base_model:
            raise ValueError("Missing checkpoint base model.")
        return self.base_model

    @modal.method()
    def sample(self, prompts: list[list[int]], count: int, parameters: SamplingParams) -> list[tuple[Rollout, ...]]:
        return self.sampler.sample(prompts, count, parameters)
