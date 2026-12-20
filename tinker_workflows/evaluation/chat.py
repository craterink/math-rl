"""Tinker's renderer-managed chat endpoint, shared by cross-family evaluations."""
import asyncio
import bisect
import os
from pathlib import Path

from tinker_workflows.data.few_shot import load_few_shot


from .formatting import BOXED
from .rendering import Message, MessageRenderer

URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"


def messages(question: str, few_shot: str = "off") -> list[Message]:
    examples = load_few_shot(few_shot, Path.cwd(), BOXED)
    return MessageRenderer(BOXED, examples).render(question)


def reasoning_length(choice):
    content_text = choice["message"].get("reasoning_content")
    if content_text is None:
        return None
    reasoning = content_text.encode()
    if not reasoning:
        return 0
    content = (choice.get("logprobs") or {}).get("content")
    if not content or any(token.get("bytes") is None for token in content):
        return None
    chunks = [bytes(token["bytes"]) for token in content]
    start = b"".join(chunks).find(reasoning)
    if start < 0:
        return None
    ends, end = [], 0
    for chunk in chunks:
        end += len(chunk)
        ends.append(end)
    return bisect.bisect_left(ends, start + len(reasoning)) - bisect.bisect_right(ends, start) + 1


async def complete(client, model, prompt, *, budget=4096, temperature=1, seed=0, measure=True, reasoning_effort=None, inspect_choice=None, top_p=1.0, top_k=-1):
    payload = dict(model=model, messages=prompt, max_tokens=budget,
                   temperature=temperature, logprobs=measure)
    if seed is not None:
        payload["seed"] = seed
    if top_p != 1.0:
        payload["top_p"] = top_p
    if top_k != -1:
        payload["top_k"] = top_k
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    for attempt in range(5):
        response = await client.post(URL, headers={"Authorization": "Bearer " + os.environ["TINKER_API_KEY"]},
                                     json=payload, timeout=240)
        if response.status_code not in (429, 500, 502, 503, 504) or attempt == 4:
            response.raise_for_status()
            break
        await asyncio.sleep(2 ** attempt)
    data = response.json()
    choice = data["choices"][0]
    extra = inspect_choice(choice) if inspect_choice else {}
    return dict(**extra, visible=choice["message"].get("content") or "",
                reasoning_tokens=reasoning_length(choice) if measure else None,
                prompt_tokens=data["usage"]["prompt_tokens"], tokens=data["usage"]["completion_tokens"],
                finish=choice["finish_reason"])
