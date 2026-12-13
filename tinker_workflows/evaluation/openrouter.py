"""OpenRouter sampling adapter for the shared math evaluation runner."""
import os


from .protocol import grade_visible

URL = "https://openrouter.ai/api/v1/chat/completions"


async def complete(client, args, row, messages, seed, index):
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
    payload = dict(options, model=args.model, messages=messages, provider={"require_parameters": True})
    if seed is not None:
        payload["seed"] = seed
    response = await client.post(URL, json=payload, headers={"Authorization": f"Bearer {key}"}, timeout=240)
    data = response.json()
    if not response.is_success or "error" in data:
        raise RuntimeError(f"OpenRouter {response.status_code}: {data.get('error')}")
    choice = data["choices"][0]
    if choice.get("finish_reason") == "error" or choice.get("error"):
        raise RuntimeError(f"OpenRouter generation failed: {choice.get('error')}")
    visible = choice["message"].get("content") or ""
    answer, correct = grade_visible(visible, row["gold_answer"])
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    sample = dict(**row, thinking_mode=args.thinking, answer=answer, correct=correct, response=visible, tokens=usage.get("completion_tokens"),
                reasoning_tokens=details.get("reasoning_tokens"), prompt_tokens=usage.get("prompt_tokens"),
                finish=choice.get("finish_reason"), provider=data.get("provider"), model=data.get("model"),
                requested_model=args.model)

    if args.samples_per_question > 1:
        sample["sample_index"] = index
    return sample
