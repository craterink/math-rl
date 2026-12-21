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
}
