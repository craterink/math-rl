"""Chat with a Tinker-hosted Qwen model or one of its saved sampler checkpoints."""
import argparse
import asyncio
import json
from pathlib import Path

import tinker
from transformers import AutoTokenizer

from tinker_workflows.evaluation.models import MODELS as MODEL_CATALOG
from tinker_workflows.evaluation.protocol import FEWSHOT, MODEL

MODELS = tuple(model for model in MODEL_CATALOG if model.startswith("Qwen/"))


def load_few_shot(choice, directory):
    if choice == "default":
        return FEWSHOT
    if choice == "off":
        return []
    return validate_few_shot(json.loads((directory / choice).read_text()))


def validate_few_shot(messages):
    if not isinstance(messages, list) or len(messages) % 2:
        raise ValueError("Few-shot JSON must contain complete user/assistant pairs.")
    for index, message in enumerate(messages):
        role = ("user", "assistant")[index % 2]
        if (not isinstance(message, dict) or message.get("role") != role
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError("Few-shot messages must alternate user and assistant with nonempty text.")
    return messages


def sampling_params(tokenizer, max_tokens):
    return tinker.SamplingParams(
        max_tokens=max_tokens, temperature=1.0,
        stop=[tokenizer.convert_tokens_to_ids("<|im_end|>")],
    )


async def create_sampler(service, model, checkpoint):
    if checkpoint:
        return await service.create_sampling_client(model_path=checkpoint)
    return await service.create_sampling_client(base_model=model)


async def sample_reply(sampler, tokenizer, params, messages):
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    prompt = tinker.ModelInput.from_ints(tokenizer.encode(rendered, add_special_tokens=False))
    response = await sampler.sample(prompt=prompt, num_samples=1, sampling_params=params)
    sequence = response.sequences[0]
    decoded = tokenizer.decode(sequence.tokens, skip_special_tokens=False)
    _, separator, visible = decoded.partition("</think>")
    # Qwen can open the thinking tag in the prompt instead of the completion.
    unfinished_thinking = not separator and (
        rendered.rfind("<think>") > rendered.rfind("</think>") or "<think>" in decoded
    )
    answer = "" if unfinished_thinking else (visible if separator else decoded)
    return answer.removesuffix("<|im_end|>").strip(), len(sequence.tokens) >= params.max_tokens


async def chat(model, checkpoint, few_shot, max_tokens):
    tokenizer = AutoTokenizer.from_pretrained(model)
    params = sampling_params(tokenizer, max_tokens)
    history = []
    with tinker.ServiceClient() as service:
        sampler = await create_sampler(service, model, checkpoint)
        print(f"Chatting with {checkpoint or model}. Commands: /fewshot, /reset, /quit")
        while True:
            try:
                line = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if line == "/quit":
                return
            if line == "/reset":
                history.clear()
                print("Conversation cleared.")
                continue
            if line == "/fewshot":
                print("Usage: /fewshot default | off | /path/to/examples.json")
                continue
            if line.startswith("/fewshot "):
                choice = line.partition(" ")[2].strip()
                try:
                    few_shot = load_few_shot(choice, Path.cwd())
                except (OSError, ValueError) as exc:
                    print(f"Could not load few-shot prompt: {exc}")
                else:
                    print(f"Few-shot prompt set to {choice}.")
                continue
            if not line:
                continue

            turn = {"role": "user", "content": line}
            answer, capped = await sample_reply(sampler, tokenizer, params, few_shot + history + [turn])
            if answer:
                print(f"Model> {answer}")
                history.extend([turn, {"role": "assistant", "content": answer}])
            if capped:
                print(f"[Reached the {max_tokens}-token cap.]")
            if not answer:
                print("[No visible answer. The turn was left out of the conversation.]")


def add_chat_options(parser):
    parser.add_argument("--config", type=Path, help="JSON config from experiments/")
    parser.add_argument("--model", choices=MODELS, help="Override the model or checkpoint tokenizer")
    parser.add_argument("--checkpoint", help="Override the sampler checkpoint URI")
    parser.add_argument("--few-shot", help="default, off, or path to a JSON message file")
    parser.add_argument("--max-tokens", type=int, default=4096)


def resolve_options(parser, args):
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

    try:
        config = json.loads(args.config.read_text()) if args.config else {}
        if not isinstance(config, dict):
            raise ValueError("Experiment config must be a JSON object.")
        model = args.model or config.get("model", MODEL)
        checkpoint = args.checkpoint or config.get("sampler_checkpoint")
        if model not in MODELS:
            raise ValueError(f"Unsupported model: {model}. Choose from {', '.join(MODELS)}.")
        if checkpoint is not None and (
            not isinstance(checkpoint, str) or not checkpoint.startswith("tinker://")
            or "/sampler_weights/" not in checkpoint
        ):
            raise ValueError("A checkpoint must be a tinker:// sampler_weights URI.")
        choice = args.few_shot or config.get("few_shot", "default")
        if not isinstance(choice, str):
            raise ValueError("few_shot must be default, off, or a JSON file path.")
        directory = args.config.parent if args.config and args.few_shot is None else Path.cwd()
        few_shot = load_few_shot(choice, directory)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return model, checkpoint, few_shot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_chat_options(parser)
    args = parser.parse_args()
    model, checkpoint, few_shot = resolve_options(parser, args)
    asyncio.run(chat(model, checkpoint, few_shot, args.max_tokens))


if __name__ == "__main__":
    main()
