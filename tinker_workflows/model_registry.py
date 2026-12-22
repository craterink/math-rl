"""Canonical model deployment IDs, tokenizers and native renderers."""

from dataclasses import dataclass, field, replace
from typing import Literal

ThinkingEffort = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    renderer_name: str
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None
    tokenizer_kwargs: dict[str, object] = field(default_factory=dict)
    thinking_kwarg: str | None = None
    effort_kwarg: str | None = None
    effort_levels: dict[ThinkingEffort, str] = field(default_factory=dict)

    def thinking_kwargs(self, *, thinking: bool, effort: ThinkingEffort) -> dict[str, object]:
        kwargs: dict[str, object] = {}
        if self.thinking_kwarg is not None:
            kwargs[self.thinking_kwarg] = thinking
        if self.effort_kwarg is not None:
            kwargs[self.effort_kwarg] = self.effort_levels[effort]
        return kwargs


INKLING_2_MINI = ModelProfile(
    model_id="thinkingmachines/Inkling-2-Mini",
    renderer_name="Inkling2",
    tokenizer_id="thinkingmachines/Inkling-2-Mini",
    tokenizer_revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
    effort_kwarg="reasoning_effort",
    effort_levels={"low": "minimal", "medium": "medium", "high": "high"},
)
INKLING_2_MINI_FREE = replace(INKLING_2_MINI, model_id="thinkingmachines/Inkling-2-Mini:peft:65536:free")


MODEL_PROFILES = {
    "inkling": INKLING_2_MINI_FREE,
    "nemotron": ModelProfile(
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "Nemotron3",
        "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        thinking_kwarg="enable_thinking",
    ),
    "gpt-oss": ModelProfile(
        "openai/gpt-oss-120b", "GptOss", "openai/gpt-oss-120b", "b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        effort_kwarg="reasoning_effort", effort_levels={"low": "low", "medium": "medium", "high": "high"},
    ),
    "glm": ModelProfile(
        "zai-org/GLM-5.3:peft:262144", "Glm53", "zai-org/GLM-5.3", "ba32f8c19c8738e2c57c71798c601d477a7bf844",
        effort_kwarg="reasoning_effort", effort_levels={"low": "low", "medium": "high", "high": "max"},
    ),
    "glm-flash": ModelProfile(
        "zai-org/GLM-5.3-Flash:peft:262144", "Glm53Flash",
        "zai-org/GLM-5.3-Flash", "46a050bec13002ad29ee795c16e61cf4fa3c4a9c",
        effort_kwarg="reasoning_effort", effort_levels={"low": "low", "medium": "high", "high": "max"},
    ),
    "kimi26": ModelProfile(
        "moonshotai/Kimi-K2.6:peft:131072", "KimiK25",
        "moonshotai/Kimi-K2.6", "7eb5002f6aadc958aed6a9177b7ed26bb94011bb",
        tokenizer_kwargs={"vocab_file": "tiktoken.model"},
        thinking_kwarg="thinking",
    ),
    "kimi31": ModelProfile(
        "moonshotai/Kimi-K3.1-Pro:peft:262144", "KimiK31Pro",
        "moonshotai/Kimi-K3.1-Pro", "c51ef0766d2cef8b78c972f97710245f9866c939",
        tokenizer_kwargs={"trust_remote_code": True},
        thinking_kwarg="thinking", effort_kwarg="thinking_effort",
        effort_levels={"low": "low", "medium": "high", "high": "max"},
    ),
}
