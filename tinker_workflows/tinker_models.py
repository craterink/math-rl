"""Canonical Tinker model configurations and tokenizer revisions."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ModelConfiguration:
    model_id: str
    tokenizer_id: str
    tokenizer_revision: str | None = None


INKLING_2_MINI = ModelConfiguration(
    model_id="thinkingmachines/Inkling-2-Mini",
    tokenizer_id="thinkingmachines/Inkling-2-Mini",
    tokenizer_revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
)
INKLING_2_MINI_FREE = replace(INKLING_2_MINI, model_id="thinkingmachines/Inkling-2-Mini:peft:65536:free")
