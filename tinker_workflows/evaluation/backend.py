"""Sample chat completions for the math evaluator."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, TypedDict, cast

import httpx

from .chat import complete
from .rendering import Message

ThinkingMode = Literal["default", "on", "off"]


@dataclass(frozen=True)
class SamplingConfig:
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    seed: int | None = None
    thinking: ThinkingMode = "default"


class CompletionDetails(TypedDict):
    reasoning: str
    reasoning_tokens: int | None
    prompt_tokens: int
    tokens: int
    finish: str


class Completion(CompletionDetails):
    visible: str


class SamplingBackend(Protocol):
    """Return visible text and token metadata for one rendered prompt."""

    async def sample(self, messages: list[Message], config: SamplingConfig) -> Completion: ...


class TinkerSamplingBackend:
    def __init__(self, client: httpx.AsyncClient, model: str) -> None:
        self._client = client
        self._model = model

    @classmethod
    @asynccontextmanager
    async def open(cls, model: str) -> AsyncIterator[TinkerSamplingBackend]:
        if not os.environ.get("TINKER_API_KEY"):
            config = Path(__file__).resolve().parent / ".env"
            line = config.read_text().strip() if config.is_file() else ""
            key, separator, value = line.partition("=")
            if key != "TINKER_API_KEY" or not separator or not value:
                raise SystemExit("Set TINKER_API_KEY in the local .env file.")
            os.environ[key] = value

        async with httpx.AsyncClient() as client:
            yield cls(client, model)

    async def sample(self, messages: list[Message], config: SamplingConfig) -> Completion:
        effort = {"default": None, "on": True, "off": False}[config.thinking]
        result = await complete(
            self._client, self._model, messages, budget=config.max_tokens, seed=config.seed,
            temperature=config.temperature, top_p=config.top_p, top_k=config.top_k,
            measure=False, reasoning_effort=effort, inspect_choice=_reasoning_text,
        )
        return cast(Completion, result)


def _reasoning_text(choice: dict) -> dict[str, str]:
    return {"reasoning": choice["message"].get("reasoning_content") or ""}
