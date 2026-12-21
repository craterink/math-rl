"""Evaluate a chat model or sampler checkpoint on a dataset."""
import argparse
import asyncio
import json
import math
from contextlib import asynccontextmanager
import os
from pathlib import Path

import httpx

from tinker_workflows.data.benchmarks import BENCHMARKS, LEVEL_BENCHMARKS, Problem, default_answer_format, load_benchmark, load_jsonl
from tinker_workflows.data.few_shot import load_few_shot
from tinker_workflows.evaluation.formatting import ANSWER_FORMATTERS
from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter, QUESTION_FORMATTERS
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.data.benchmarks import benchmark_question_formatter
from tinker_workflows.evaluation.metrics import pass_at_k
from tinker_workflows.evaluation.chat import complete


def reasoning_text(choice):
    return {"reasoning": choice["message"].get("reasoning_content") or ""}


ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def chat_session(args):
    if not os.environ.get("TINKER_API_KEY"):
        config = ROOT / ".env"
        line = config.read_text().strip() if config.is_file() else ""
        key, separator, value = line.partition("=")
        if key != "TINKER_API_KEY" or not separator or not value:
            raise SystemExit("Set TINKER_API_KEY in the local .env file.")
        os.environ[key] = value

    async with httpx.AsyncClient() as client:
        async def draw(prompt, seed):
            effort = {"default": None, "on": True, "off": False}[args.thinking]
            return await complete(
                client, args.checkpoint or args.model, prompt, budget=args.max_tokens, seed=seed,
                temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                measure=False, reasoning_effort=effort, inspect_choice=reasoning_text,
            )

        yield draw


async def main(args):
    if args.benchmark:
        rows = load_benchmark(args.benchmark, split=args.split, level=args.level)
    else:
        rows = load_jsonl(args.dataset)
    if args.limit:
        rows = rows[:args.limit]
    questions = (
        QUESTION_FORMATTERS[args.question_format] if args.question_format else benchmark_question_formatter(args.benchmark)
    )
    if args.few_shot is None:
        args.few_shot = "off" if isinstance(questions, MultipleChoiceQuestionFormatter) or args.answer_format == "choice" else "strawberry"
    try:
        examples = load_few_shot(args.few_shot, Path.cwd(), ANSWER_FORMATTERS[args.answer_format], questions)
    except (ValueError, OSError) as error:
        raise SystemExit(str(error)) from error
    renderer = MessageRenderer(ANSWER_FORMATTERS[args.answer_format], few_shot=examples, nudges=args.nudge,
                               question_formatter=questions)
    concurrency = asyncio.Semaphore(16)
    session = chat_session
    if args.backend == "modal":
        from .modal_chat import modal_chat_session
        session = modal_chat_session
    async with session(args) as generate:
        async def evaluate(row: Problem):
            prompt = renderer.render(row)
            reference = renderer.format_question(row)

            async def draw(index):
                seed = None if args.seed is None else args.seed + index
                async with concurrency:
                    result = await generate(prompt, seed)
                visible = result.pop("visible")
                if not isinstance(visible, str):
                    raise TypeError("Expected visible response text.")
                answer, correct = renderer.grade(row, visible)
                sample = dict(**row.to_dict(), **result, response=visible, answer=answer, correct=correct, thinking_mode=args.thinking)
                sample["rendered_choice_labels"] = reference.valid_labels
                sample["rendered_gold_answer"] = reference.expected_answer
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
        print(row["eval_index"], row["answer"], row["rendered_gold_answer"], row["correct"], row["tokens"])
    if groups:
        n = args.samples_per_question
        correct_counts = [sum(bool(sample["correct"]) for sample in group) for group in groups]
        for k in sorted(set(args.pass_k)):
            score = pass_at_k(correct_counts, n, k)
            print(f"pass@{k}: {score:.2%} ({len(groups)} questions, {n} samples per question)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path, help="Input JSONL file")
    data.add_argument("--benchmark", choices=BENCHMARKS)
    parser.add_argument("--split", help="Override the published split for a named benchmark")
    parser.add_argument("--level", type=int, choices=range(1, 6), help="Filter MATH problems by difficulty")
    parser.add_argument("--backend", choices=("tinker", "modal"), default="tinker")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", help="Base chat model ID")
    model.add_argument("--checkpoint", help="Saved sampler URI")
    parser.add_argument("--limit", type=int, default=0, help="First N examples; 0 uses the full split")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=ROOT / "rollouts.jsonl")
    parser.add_argument("--thinking", choices=("default", "on", "off"), default="default",
                        help="Request a reasoning mode on models that support it")
    parser.add_argument("--question-format", choices=QUESTION_FORMATTERS, help="Override the benchmark question format")
    parser.add_argument("--answer-format", choices=ANSWER_FORMATTERS)
    parser.add_argument("--nudge", action="append", default=[], help="Append a prompt instruction")
    parser.add_argument("--few-shot", metavar="NAME|off|FILE")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples-per-question", type=int, default=1)
    parser.add_argument("--pass-k", nargs="+", type=int, default=[1], metavar="K")
    args = parser.parse_args()
    args.answer_format = args.answer_format or default_answer_format(args.benchmark)
    if any(k < 1 or k > args.samples_per_question for k in args.pass_k):
        parser.error("Each pass@k needs 1 <= k <= samples-per-question.")
    if not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("Use a finite nonnegative temperature and 0 < top-p <= 1.")
    if args.top_k != -1 and args.top_k < 1:
        parser.error("Use a positive top-k or -1 for unlimited.")
    if args.split and not args.benchmark:
        parser.error("--split requires --benchmark")
    if args.level is not None and args.benchmark not in LEVEL_BENCHMARKS:
        parser.error("--level requires --benchmark math500 or math_lighteval")
    if args.limit < 0 or args.max_tokens < 1:
        parser.error("--limit must be nonnegative and --max-tokens must be positive")
    asyncio.run(main(args))
