"""Evaluate a Tinker-hosted Qwen model or sampler checkpoint on a math dataset."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import tinker
from transformers import AutoTokenizer

from tinker_workflows.evaluation.benchmarks import BENCHMARKS, load_benchmark
from tinker_workflows.evaluation.protocol import FEWSHOT, MODEL, SUFFIX, grade_completion, load_dataset

ROOT = Path(__file__).resolve().parent
MODELS = (MODEL, "Qwen/Qwen3.5-9B", "Qwen/Qwen3.6-35B-A3B")


async def main(args):
    if not os.environ.get("TINKER_API_KEY"):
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
    with tinker.ServiceClient() as service:
        if args.checkpoint:
            sampler = await service.create_sampling_client(model_path=args.checkpoint)
        else:
            sampler = await service.create_sampling_client(base_model=args.model)
        tokenizer = AutoTokenizer.from_pretrained(args.model or MODEL)
        stop = [tokenizer.convert_tokens_to_ids("<|im_end|>")]

        async def evaluate(row):
            messages = FEWSHOT + [{"role": "user", "content": row["question"] + SUFFIX}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            tokens = tokenizer.encode(rendered, add_special_tokens=False)
            async with concurrency:
                result = await sampler.sample(
                    prompt=tinker.ModelInput.from_ints(tokens), num_samples=1,
                    sampling_params=tinker.SamplingParams(
                        max_tokens=args.max_tokens, temperature=1.0, stop=stop,
                    ),
                )
            generated = result.sequences[0].tokens
            decoded = tokenizer.decode(generated, skip_special_tokens=False)
            answer, correct = grade_completion(decoded, row["gold_answer"])
            return dict(**row, answer=answer, correct=correct, tokens=len(generated), response=decoded)

        results = await asyncio.gather(*(evaluate(row) for row in rows))

    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results)
    )
    for row in results:
        print(row["eval_index"], row["answer"], row["gold_answer"], row["correct"], row["tokens"])
    print(f"Passed {sum(row['correct'] for row in results)}/{len(results)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path, help="Input JSONL file")
    data.add_argument("--benchmark", choices=BENCHMARKS)
    parser.add_argument("--split", help="Override the published split for a named benchmark")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", choices=MODELS, help="Tinker-hosted chat model ID")
    model.add_argument("--checkpoint", help="Saved Qwen3.5-4B Tinker sampler URI")
    parser.add_argument("--limit", type=int, default=0, help="First N examples; 0 uses the full split")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=ROOT / "rollouts.jsonl")
    args = parser.parse_args()
    if args.split and not args.benchmark:
        parser.error("--split requires --benchmark")
    if args.limit < 0 or args.max_tokens < 1:
        parser.error("--limit must be nonnegative and --max-tokens must be positive")
    asyncio.run(main(args))
