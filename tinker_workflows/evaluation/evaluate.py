"""Evaluate a Tinker model, checkpoint, or OpenRouter chat model on a math dataset."""
import argparse
import asyncio
import json
import math
import os
import httpx
from pathlib import Path

from tinker_workflows.evaluation.benchmarks import BENCHMARKS, load_benchmark
from tinker_workflows.evaluation.protocol import load_few_shot, SUFFIX, grade_visible, load_dataset
from tinker_workflows.evaluation.metrics import pass_at_k
from tinker_workflows.evaluation.chat import complete


def reasoning_text(choice):
    return {"reasoning": choice["message"].get("reasoning_content") or ""}


ROOT = Path(__file__).resolve().parent


async def main(args):
    if args.backend == "tinker" and not os.environ.get("TINKER_API_KEY"):
        config = ROOT / ".env"
        line = config.read_text().strip() if config.is_file() else ""
        key, separator, value = line.partition("=")
        if key != "TINKER_API_KEY" or not separator or not value:
            raise SystemExit("Set TINKER_API_KEY in the local .env file.")
        os.environ[key] = value

    rows = load_benchmark(args.benchmark, split=args.split) if args.benchmark else load_dataset(args.dataset)
    if args.limit:
        rows = rows[:args.limit]
    concurrency = asyncio.Semaphore(16)
    effort = {"default": None, "on": True, "off": False}[args.thinking]
    async with httpx.AsyncClient() as client:
        async def evaluate(row):
            prompt = args.examples + [{"role": "user", "content": row["question"] + SUFFIX}]

            async def draw(index):
                seed = None if args.seed is None else args.seed + index
                async with concurrency:
                    if args.backend == "openrouter":
                        from .openrouter import complete as provider_complete
                        return await provider_complete(client, args, row, prompt, seed, index)
                    result = await complete(client, args.checkpoint or args.model, prompt, budget=args.max_tokens,
                                            seed=seed, temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                            measure=False, reasoning_effort=effort, inspect_choice=reasoning_text)
                visible = result.pop("visible")
                answer, correct = grade_visible(visible, row["gold_answer"])
                sample = dict(**row, **result, response=visible, answer=answer, correct=correct, thinking_mode=args.thinking)
                if args.samples_per_question > 1:
                    sample["sample_index"] = index
                return sample

            return await asyncio.gather(*(draw(i) for i in range(args.samples_per_question)))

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
    model.add_argument("--checkpoint", help="Saved Tinker sampler URI")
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
