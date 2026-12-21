"""Sampler checkpoints on the shared Modal volume."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from peft import PeftModel

VOLUME = "math-rl-adapters"
ROOT = Path("/checkpoints")


@dataclass(frozen=True)
class Checkpoint:
    run: str
    name: str

    def __post_init__(self):
        for part in (self.run, self.name):
            if not part or part in (".", "..") or Path(part).name != part:
                raise ValueError("Use a single directory name for each checkpoint component.")

    @property
    def uri(self) -> str:
        return f"modal://{VOLUME}/{self.run}/{self.name}"

    @classmethod
    def parse(cls, uri: str) -> Checkpoint:
        prefix = f"modal://{VOLUME}/"
        parts = uri.removeprefix(prefix).split("/")
        if not uri.startswith(prefix) or len(parts) != 2:
            raise ValueError("Expected a Modal sampler checkpoint URI.")
        return cls(*parts)

    def save(self, model: PeftModel, root: Path = ROOT) -> None:
        run = root / self.run
        run.mkdir(exist_ok=True)
        target = run / self.name
        if target.exists():
            raise FileExistsError(target)
        with TemporaryDirectory(dir=run) as temporary:
            staged = Path(temporary) / "adapter"
            model.save_pretrained(str(staged))
            staged.rename(target)

    def load(self, root: Path = ROOT, **kwargs) -> PeftModel:
        from peft import PeftConfig, PeftModel
        from transformers import AutoModelForCausalLM

        path = root / self.run / self.name
        if not path.is_dir():
            raise FileNotFoundError(path)
        config = PeftConfig.from_pretrained(str(path))
        if not config.base_model_name_or_path:
            raise ValueError("Missing checkpoint base model.")
        base = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path, **kwargs)
        return PeftModel.from_pretrained(base, str(path)).eval()
