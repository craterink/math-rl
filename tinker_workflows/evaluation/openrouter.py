"""OpenRouter sampling adapter for the shared math evaluation runner."""
from contextlib import asynccontextmanager
from functools import partial
import os

import httpx

from .protocol import grade_visible

URL = "https://openrouter.ai/api/v1/chat/completions"


@asynccontextmanager
async def sampler(args):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("Set OPENROUTER_API_KEY to use the OpenRouter backend.")
    options = {"max_completion_tokens": args.max_tokens}
    for name in ("temperature", "top_p", "top_k"):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    if args.thinking != "default":
        options["reasoning"] = {"enabled": args.thinking == "on"}
    async with httpx.AsyncClient(headers={"Authorization": f"Bearer {key}"}, timeout=240) as client:
        async def draw(messages, gold, seed):
            payload = dict(options, model=args.model, messages=messages, provider={"require_parameters": True})
            if seed is not None:
                payload["seed"] = seed
            response = await client.post(URL, json=payload)
            data = response.json()
            if not response.is_success or "error" in data:
                raise RuntimeError(f"OpenRouter {response.status_code}: {data.get('error')}")
            choice = data["choices"][0]
            if choice.get("finish_reason") == "error" or choice.get("error"):
                raise RuntimeError(f"OpenRouter generation failed: {choice.get('error')}")
            visible = choice["message"].get("content") or ""
            answer, correct = grade_visible(visible, gold)
            usage = data.get("usage") or {}
            details = usage.get("completion_tokens_details") or {}
            return dict(answer=answer, correct=correct, response=visible, tokens=usage.get("completion_tokens"),
                        reasoning_tokens=details.get("reasoning_tokens"), prompt_tokens=usage.get("prompt_tokens"),
                        finish=choice.get("finish_reason"), provider=data.get("provider"), model=data.get("model"),
                        requested_model=args.model)

        def prepare(messages, gold):
            return partial(draw, messages, gold)

        yield prepare
