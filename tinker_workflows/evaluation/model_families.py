"""Pinned model profiles for paired reasoning and direct-answer evaluation."""

from dataclasses import dataclass

from transformers import AutoTokenizer

from tinker_workflows.tinker_models import ModelConfiguration
from tinker_workflows.training.evaluation import PolicyEvaluator


@dataclass(frozen=True)
class ModelFamily:
    model: ModelConfiguration
    visible_start: str = "</think>"
    effort: str | None = "low"
    extra_stops: tuple[str, ...] = ()
    evaluator: type[PolicyEvaluator] = PolicyEvaluator

    def tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model.tokenizer_id, revision=self.model.tokenizer_revision)


FAMILIES: dict[str, ModelFamily] = {
    "nemotron": ModelFamily(
        ModelConfiguration(
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        ),
        effort=None,
    ),
}
