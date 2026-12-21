"""Pinned model profiles for paired reasoning and direct-answer evaluation."""

from dataclasses import dataclass

from huggingface_hub import snapshot_download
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


class GptOssFamily(ModelFamily):
    def tokenizer(self):
        tokenizer = super().tokenizer()
        # Freeze the template date so identical prompts remain replayable.
        tokenizer.chat_template = tokenizer.chat_template.replace(
            'strftime_now("%Y-%m-%d")', '"2026-12-21"'
        )
        return tokenizer


class Kimi2Family(ModelFamily):
    def tokenizer(self):
        # Offline conversion needs tiktoken.model in a local directory.
        folder = snapshot_download(
            self.model.tokenizer_id, revision=self.model.tokenizer_revision,
            allow_patterns=["config.json", "tokenizer_config.json", "chat_template.jinja", "tiktoken.model"],
        )
        return AutoTokenizer.from_pretrained(folder)


FAMILIES: dict[str, ModelFamily] = {
    "nemotron": ModelFamily(
        ModelConfiguration(
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
            "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        ),
        effort=None,
    ),
    "gpt-oss": GptOssFamily(
        ModelConfiguration("openai/gpt-oss-120b", "openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
        visible_start="<|channel|>final<|message|>",
    ),
    "glm": ModelFamily(
        ModelConfiguration("zai-org/GLM-5.3:peft:262144", "zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844"),
        extra_stops=("<|user|>", "<|observation|>"),
    ),
    "glm-flash": ModelFamily(
        ModelConfiguration("zai-org/GLM-5.3-Flash:peft:262144", "zai-org/GLM-5.3-Flash",
                           "46a050bec13002ad29ee795c16e61cf4fa3c4a9c"),
        extra_stops=("<|user|>", "<|observation|>"),
    ),
    "kimi26": Kimi2Family(
        ModelConfiguration("moonshotai/Kimi-K2.6:peft:131072", "moonshotai/Kimi-K2.6",
                           "7eb5002f6aadc958aed6a9177b7ed26bb94011bb"),
        effort=None, extra_stops=("<|im_end|>",),
    ),
}
