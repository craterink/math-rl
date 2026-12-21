"""Adapt token-level Modal sampling to the standalone evaluator's chat output."""

from contextlib import asynccontextmanager

from transformers import AutoTokenizer

from tinker_workflows.training.backend import SamplingParams
from tinker_workflows.training.evaluation import encode_chat
from tinker_workflows.training.modal.backend import ModalManagedBackend


def response_parts(tokenizer, prompt: list[int], tokens: list[int]) -> tuple[str, str]:
    if getattr(tokenizer, "response_template", None):
        message = tokenizer.parse_response(tokens, prefix=prompt)
        return message.get("content") or "", message.get("reasoning_content") or message.get("reasoning") or ""
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    # Some Qwen templates prefill the opening tag in the prompt.
    reasoning, end, visible = text.partition("</think>")
    if end:
        return visible.strip(), reasoning.removeprefix("<think>").strip()
    if text.startswith("<think>"):
        return "", text.removeprefix("<think>").strip()
    return text, ""


@asynccontextmanager
async def modal_chat_session(args):
    managed = ModalManagedBackend.sampling(base_model=args.model, model_path=args.checkpoint)
    async with managed.open() as sampler:
        tokenizer = AutoTokenizer.from_pretrained(sampler.model)
        options = {} if args.thinking == "default" else {"enable_thinking": args.thinking == "on"}

        async def draw(prompt, seed):
            ids = encode_chat(tokenizer, prompt, add_generation_prompt=True, **options)
            params = SamplingParams(
                args.max_tokens, args.temperature, seed=seed, top_p=args.top_p, top_k=args.top_k,
            )
            rollout = await sampler.sample_one(ids, params)
            visible, reasoning = response_parts(tokenizer, ids, rollout.tokens)
            return dict(
                visible=visible, reasoning=reasoning, reasoning_tokens=None,
                prompt_tokens=len(ids), tokens=len(rollout.tokens), finish=rollout.stop_reason,
            )

        yield draw
