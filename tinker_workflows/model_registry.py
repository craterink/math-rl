"""Canonical model deployment IDs, tokenizers and native renderers."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    renderer_name: str
    tokenizer_id: str | None = None
    tokenizer_revision: str | None = None


INKLING_2_MINI = ModelProfile(
    model_id="thinkingmachines/Inkling-2-Mini",
    renderer_name="Inkling2",
    tokenizer_id="thinkingmachines/Inkling-2-Mini",
    tokenizer_revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
)
INKLING_2_MINI_FREE = replace(INKLING_2_MINI, model_id="thinkingmachines/Inkling-2-Mini:peft:65536:free")


MODEL_PROFILES = {
    "inkling": INKLING_2_MINI_FREE,
    "nemotron": ModelProfile("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "Nemotron3"),
    "gpt-oss": ModelProfile("openai/gpt-oss-120b", "GptOss"),
    "glm": ModelProfile("zai-org/GLM-5.3:peft:262144", "Glm53"),
    "glm-flash": ModelProfile("zai-org/GLM-5.3-Flash:peft:262144", "Glm53Flash"),
    "kimi26": ModelProfile("moonshotai/Kimi-K2.6:peft:131072", "KimiK25"),
    "kimi31": ModelProfile("moonshotai/Kimi-K3.1-Pro:peft:262144", "KimiK31Pro"),
}
