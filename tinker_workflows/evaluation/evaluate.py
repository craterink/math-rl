"""Evaluate a Tinker model, checkpoint, or OpenRouter chat model on a math dataset."""
import argparse
import asyncio
import json
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path

from tinker_workflows.evaluation.benchmarks import BENCHMARKS, load_benchmark
from tinker_workflows.evaluation.metrics import pass_at_k
from tinker_workflows.evaluation.protocol import load_few_shot, MODEL, SUFFIX, grade_completion, grade_visible, load_dataset

ROOT = Path(__file__).resolve().parent
MODELS = (MODEL, "Qwen/Qwen3.5-9B", "Qwen/Qwen3.6-35B-A3B")


@asynccontextmanager
async def tinker_sampler(args):
    import tinker
    from transformers import AutoTokenizer

    if not os.environ.get("TINKER_API_KEY"):
        config = ROOT / ".env"
        line = config.read_text().strip() if config.is_file() else ""
        key, separator, value = line.partition("=")
        if key != "TINKER_API_KEY" or not separator or not value:
            raise SystemExit("Set TINKER_API_KEY in the local .env file.")
        os.environ[key] = value

    with tinker.ServiceClient() as service:
        if args.checkpoint:
            sampler = await service.create_sampling_client(model_path=args.checkpoint)
        else:
            sampler = await service.create_sampling_client(base_model=args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model or MODEL)
        stop = [tokenizer.convert_tokens_to_ids("<|im_end|>")]

        def prepare(messages, gold):
            options = {} if args.thinking == "default" else {"enable_thinking": args.thinking == "on"}
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
            if args.thinking != "default":
                # Unsupported template kwargs can be silently ignored by Transformers.
                prefix = rendered.rstrip()
                expected = "<think>" if args.thinking == "on" else "</think>"
                if not prefix.endswith(expected):
                    raise ValueError(f"Chat template did not render the requested mode {args.thinking!r}")
            tokens = tokenizer.encode(rendered, add_special_tokens=False)

            async def draw(seed):
                result = await sampler.sample(
                    prompt=tinker.ModelInput.from_ints(tokens), num_samples=1,
                    sampling_params=tinker.SamplingParams(
                        max_tokens=args.max_tokens, temperature=args.temperature, stop=stop,
                        top_p=args.top_p, top_k=args.top_k, seed=seed,
                    ),
                )
                sequence = result.sequences[0]
                decoded = tokenizer.decode(sequence.tokens, skip_special_tokens=False)
                if args.thinking == "off":
                    # The prompt already contains the closed thinking block.
                    _, separator, tail = decoded.partition("</think>")
                    answer, correct = grade_visible(tail if separator else decoded, gold)
                else:
                    answer, correct = grade_completion(decoded, gold)
                return dict(answer=answer, correct=correct, tokens=len(sequence.tokens), response=decoded)
            return draw

        yield prepare


async def main(args):
    if args.backend == "openrouter":
        from .openrouter import sampler
    else:
        sampler = tinker_sampler
    rows = load_benchmark(args.benchmark, split=args.split) if args.benchmark else load_dataset(args.dataset)
    if args.limit:
        rows = rows[:args.limit]
    concurrency = asyncio.Semaphore(16)
    async with sampler(args) as prepare:
        async def evaluate(row):
            messages = args.examples + [{"role": "user", "content": row["question"] + SUFFIX}]
            sample_completion = prepare(messages, row["gold_answer"])

            async def draw(index):
                seed = None if args.seed is None else args.seed + index
                async with concurrency:
                    completion = await sample_completion(seed)
                sample = {**row, **completion, "thinking_mode": args.thinking}
                if args.samples_per_question > 1:
                    sample["sample_index"] = index
                return sample

            samples = await asyncio.gather(*(draw(i) for i in range(args.samples_per_question)))
            return samples

        groups = await asyncio.gather(*(evaluate(row) for row in rows))

    results = [sample for group in groups for sample in group]
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results)
    )
    for row in results:
        print(row["eval_index"], row["answer"], row["gold_answer"], row["correct"], row["tokens"])
    if groups:
        n = args.samples_per_question
        correct_counts = [sum(sample["correct"] for sample in group) for group in groups]
        for k in sorted(set(args.pass_k)):
            score = pass_at_k(correct_counts, n, k)
            print(f"pass@{k}: {score:.2%} ({len(groups)} questions, {n} samples per question)")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path, help="Input JSONL file")
    data.add_argument("--benchmark", choices=BENCHMARKS)
    parser.add_argument("--split", help="Override the published split for a named benchmark")
    parser.add_argument("--backend", choices=("tinker", "openrouter"), default="tinker")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", help="Tinker-hosted model ID or OpenRouter model slug")
    model.add_argument("--checkpoint", help="Saved Qwen3.5-4B Tinker sampler URI")
    parser.add_argument("--limit", type=int, default=0, help="First N examples; 0 uses the full split")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=ROOT / "rollouts.jsonl")
    parser.add_argument("--thinking", choices=("default", "on", "off"), default="default",
                        help="Request a thinking mode where supported")
    parser.add_argument("--few-shot", default="default", metavar="default|off|FILE")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples-per-question", type=int, default=1)
    parser.add_argument("--pass-k", nargs="+", type=int, default=[1], metavar="K")
    args = parser.parse_args(argv)
    if args.backend == "openrouter":
        if args.checkpoint:
            parser.error("--checkpoint requires --backend tinker")
        if args.top_k is not None and args.top_k < 1:
            parser.error("OpenRouter --top-k must be positive, or omit it for provider defaults.")
    else:
        if args.model and args.model not in MODELS:
            parser.error(f"Available Tinker models: {', '.join(MODELS)}")
        args.temperature = 1.0 if args.temperature is None else args.temperature
        args.top_p = 1.0 if args.top_p is None else args.top_p
        args.top_k = -1 if args.top_k is None else args.top_k
    if any(k < 1 or k > args.samples_per_question for k in args.pass_k):
        parser.error("Each pass@k needs 1 <= k <= samples-per-question.")
    if ((args.temperature is not None and (not math.isfinite(args.temperature) or args.temperature < 0))
            or (args.top_p is not None and not 0 < args.top_p <= 1)):
        parser.error("Use a finite nonnegative temperature and 0 < top-p <= 1.")
    if args.top_k is not None and args.top_k != -1 and args.top_k < 1:
        parser.error("Use a positive top-k or -1 for unlimited.")
    try:
        args.examples = load_few_shot(args.few_shot, Path.cwd())
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.split and not args.benchmark:
        parser.error("--split requires --benchmark")
    if args.limit < 0 or args.max_tokens < 1:
        parser.error("--limit must be nonnegative and --max-tokens must be positive")
    return args


if __name__ == "__main__":
    asyncio.run(main(parse_args()))
