"""Sample OpenRouter chat completions."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx

from .backend import Completion, SamplingConfig
from .rendering import Message

URL = "https://openrouter.ai/api/v1/chat/completions"


class OpenRouterChatBackend:
    def __init__(self, client: httpx.AsyncClient, model: str) -> None:
        self._client = client
        self._model = model

    @classmethod
    @asynccontextmanager
    async def open(cls, model: str) -> AsyncIterator[OpenRouterChatBackend]:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("Set OPENROUTER_API_KEY to use the OpenRouter backend.")
        async with httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"}, timeout=240) as client:
            yield cls(client, model)

    async def sample(self, messages: list[Message], config: SamplingConfig) -> Completion:
        payload: dict[str, object] = {
            "model": self._model,
            "messages": messages,
            "max_completion_tokens": config.max_tokens,
            "provider": {"require_parameters": True},
        }
        optional = {
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k if config.top_k != -1 else None,
            "seed": config.seed,
        }
        payload.update({name: value for name, value in optional.items() if value is not None})
        if config.thinking != "default":
            payload["reasoning"] = {"enabled": config.thinking == "on"}

        response = await self._client.post(URL, json=payload)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise RuntimeError(f"OpenRouter generation failed: {data['error']}")
        choice = data["choices"][0]
        if choice.get("finish_reason") == "error" or choice.get("error"):
            raise RuntimeError(f"OpenRouter generation failed: {choice.get('error')}")

        message = choice["message"]
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        return Completion(
            visible=message.get("content") or "",
            reasoning=message.get("reasoning") or message.get("reasoning_content") or "",
            prompt_tokens=usage.get("prompt_tokens"),
            tokens=usage.get("completion_tokens"),
            reasoning_tokens=details.get("reasoning_tokens"),
            finish=choice.get("finish_reason"),
            provider=data.get("provider"),
            model=data.get("model"),
            requested_model=self._model,
        )
