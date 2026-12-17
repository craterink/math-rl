"""Sample and grade chat completions on a math dataset."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path

from collections.abc import Sequence
from dataclasses import replace
from typing import NotRequired

from tinker_workflows.data.benchmarks import BENCHMARKS, LEVEL_BENCHMARKS, Problem, load_benchmark, load_jsonl
from tinker_workflows.data.few_shot import load_few_shot
from tinker_workflows.evaluation.formatting import FORMATTERS
from tinker_workflows.evaluation.rendering import Renderer
from tinker_workflows.evaluation.metrics import pass_at_k
from tinker_workflows.evaluation.backend import (
    Completion, CompletionDetails, SamplingBackend, SamplingConfig, ThinkingMode, TinkerSamplingBackend,
)
from tinker_workflows.evaluation.hooks import EvaluationHooks, GradeEvent, SampleEvent


ROOT = Path(__file__).resolve().parent


class ScoredSample(Problem, CompletionDetails):
    response: str
    answer: str | None
    correct: bool
    thinking_mode: ThinkingMode
    sample_index: NotRequired[int]


async def evaluate_rows(
    rows: Sequence[Problem],
    renderer: Renderer,
    backend: SamplingBackend,
    config: SamplingConfig,
    *,
    samples_per_question: int,
    hooks: EvaluationHooks | None = None,
) -> list[list[ScoredSample]]:
    concurrency = asyncio.Semaphore(16)

    async def evaluate(row: Problem) -> list[ScoredSample]:
        prompt = renderer.render(row)

        async def draw(index: int) -> ScoredSample:
            request = config if config.seed is None else replace(config, seed=config.seed + index)
            async with concurrency:
                result = await backend.sample(prompt, request)
            if hooks is not None:
                await hooks.after_sample.emit(SampleEvent(Problem(**row), index, Completion(**result)))
            answer, correct = renderer.formatter.grade(result["visible"], row["gold_answer"])
            sample = ScoredSample(
                **row, reasoning=result["reasoning"], reasoning_tokens=result["reasoning_tokens"],
                prompt_tokens=result["prompt_tokens"], tokens=result["tokens"], finish=result["finish"],
                response=result["visible"], answer=answer, correct=correct, thinking_mode=config.thinking,
            )
            if samples_per_question > 1:
                sample["sample_index"] = index
            if hooks is not None:
                await hooks.after_grade.emit(GradeEvent(ScoredSample(**sample)))
            return sample

        return await asyncio.gather(*(draw(i) for i in range(samples_per_question)))

    return await asyncio.gather(*(evaluate(row) for row in rows))


async def main(args: argparse.Namespace) -> None:
    if args.benchmark:
        rows = load_benchmark(args.benchmark, split=args.split, level=args.level)
    else:
        rows = load_jsonl(args.dataset)
    if args.limit:
        rows = rows[:args.limit]
    renderer = Renderer(FORMATTERS[args.answer_format], few_shot=args.examples, nudges=args.nudge)
    config = SamplingConfig(args.max_tokens, args.temperature, args.top_p, args.top_k, args.seed, args.thinking)
    if args.backend == "modal":
        from tinker_workflows.evaluation.modal_backend import ModalSamplingBackend

        context = ModalSamplingBackend.open(
            args.model, response_start=args.response_start, response_end=args.response_end,
        )
    else:
        context = TinkerSamplingBackend.open(args.checkpoint or args.model)
    async with context as backend:
        groups = await evaluate_rows(rows, renderer, backend, config, samples_per_question=args.samples_per_question)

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--dataset", type=Path, help="Input JSONL file")
    data.add_argument("--benchmark", choices=BENCHMARKS)
    parser.add_argument("--split", help="Override the published split for a named benchmark")
    parser.add_argument("--level", type=int, choices=range(1, 6), help="Filter MATH problems by difficulty")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", help="Tinker or Hugging Face model ID")
    model.add_argument("--checkpoint", help="Saved Tinker sampler URI")
    parser.add_argument("--backend", choices=("tinker", "modal"), default="tinker")
    parser.add_argument("--response-start", default="", help="Modal visible response start marker")
    parser.add_argument("--response-end", default="", help="Modal visible response end marker")
    parser.add_argument("--limit", type=int, default=0, help="First N examples; 0 uses the full split")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, default=ROOT / "rollouts.jsonl")
    parser.add_argument("--thinking", choices=("default", "on", "off"), default="default",
                        help="Request a reasoning mode on models that support it")
    parser.add_argument("--answer-format", choices=FORMATTERS, default="boxed")
    parser.add_argument("--nudge", action="append", default=[], help="Append a prompt instruction")
    parser.add_argument("--few-shot", default="strawberry", metavar="NAME|off|FILE")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--samples-per-question", type=int, default=1)
    parser.add_argument("--pass-k", nargs="+", type=int, default=[1], metavar="K")
    args = parser.parse_args()
    if args.backend == "modal" and args.checkpoint:
        parser.error("--checkpoint is supported by the Tinker backend")
    if args.backend == "tinker" and (args.response_start or args.response_end):
        parser.error("Response markers require --backend modal")
    if any(k < 1 or k > args.samples_per_question for k in args.pass_k):
        parser.error("Each pass@k needs 1 <= k <= samples-per-question.")
    if not math.isfinite(args.temperature) or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("Use a finite nonnegative temperature and 0 < top-p <= 1.")
    if args.top_k != -1 and args.top_k < 1:
        parser.error("Use a positive top-k or -1 for unlimited.")
    try:
        args.examples = load_few_shot(args.few_shot, Path.cwd(), FORMATTERS[args.answer_format])
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.split and not args.benchmark:
        parser.error("--split requires --benchmark")
    if args.level is not None and args.benchmark not in LEVEL_BENCHMARKS:
        parser.error("--level requires --benchmark math500 or math_lighteval")
    if args.limit < 0 or args.max_tokens < 1:
        parser.error("--limit must be nonnegative and --max-tokens must be positive")
    asyncio.run(main(args))
