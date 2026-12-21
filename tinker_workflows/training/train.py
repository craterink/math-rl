"""Run group-relative LoRA training on a benchmark or JSONL dataset."""

from __future__ import annotations

import argparse
import asyncio
from contextlib import aclosing, nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import random
from collections.abc import Sequence
from typing import get_args

from tinker.types import AdamParams
from transformers import AutoTokenizer

from tinker_workflows.data.benchmarks import BENCHMARKS, default_answer_format, load_benchmark, load_jsonl
from tinker_workflows.data.few_shot import load_few_shot
from tinker_workflows.evaluation.decoding import make_response_decoder
from tinker_workflows.evaluation.formatting import ANSWER_FORMATTERS
from tinker_workflows.evaluation.question_formatting import QUESTION_FORMATTERS
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.data.benchmarks import benchmark_question_formatter
from tinker_workflows.training.backend import TinkerManagedBackend
from tinker_workflows.training.configs import EvalConfig, OptimizerSettings, Target, TinkerLoRABackendConfig, TrainerConfig
from tinker_workflows.training.modal.backend import ModalManagedBackend
from tinker_workflows.training.configs import ModalLoRABackendConfig
from tinker_workflows.training.rl_loss import RLLossName
from tinker_workflows.training.rl_trainer import SyncRLTrainer


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--benchmark", choices=BENCHMARKS)
    source.add_argument("--dataset", type=Path, help="JSONL questions")
    parser.add_argument("--split", help="Benchmark split")
    parser.add_argument("--level", type=int, choices=range(1, 6), help="Benchmark difficulty level")
    parser.add_argument("--backend", choices=("tinker", "modal"), default="tinker")
    parser.add_argument("--model", required=True, help="Base model ID")
    parser.add_argument("--tokenizer", help="Hugging Face tokenizer ID or local path; defaults to the base model")
    parser.add_argument(
        "--response-start", help="Require this marker and grade text after its last occurrence",
    )
    parser.add_argument("--response-end", help="Stop grading at this marker")
    parser.add_argument("--question-format", choices=QUESTION_FORMATTERS, help="Override the benchmark question format")
    parser.add_argument("--answer-format", choices=ANSWER_FORMATTERS)
    parser.add_argument("--few-shot", default="off", metavar="NAME|off|FILE")
    parser.add_argument("--nudge", action="append", default=[])
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--targets", nargs="+", choices=get_args(Target), default=("mlp", "attn", "unembed"))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--groups-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--loss", choices=get_args(RLLossName),
                        default="importance_sampling")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-dataset", type=Path, help="Independent held-out JSONL instead of splitting the source")
    parser.add_argument("--eval-examples", type=int, default=16)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-temperature", type=float, default=1.0)
    parser.add_argument("--eval-max-tokens", type=int, help="Defaults to --max-tokens")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--output", type=Path, help="Also write step metrics to a new JSONL file")
    args = parser.parse_args(argv)
    args.answer_format = args.answer_format or default_answer_format(args.benchmark)
    if args.dataset and (args.level is not None or args.split):
        parser.error("--split and --level require --benchmark")
    if args.eval_examples < 1:
        parser.error("--eval-examples must be positive")
    return args


def training_backend(args: argparse.Namespace):
    config_type = ModalLoRABackendConfig if args.backend == "modal" else TinkerLoRABackendConfig
    config = config_type(
        model=args.model, rank=args.rank, loss=args.loss, targets=tuple(args.targets),
        optimizer=OptimizerSettings(params=AdamParams(learning_rate=args.learning_rate)),
        concurrency=args.concurrency, seed=args.seed,
    )
    if isinstance(config, ModalLoRABackendConfig):
        return ModalManagedBackend.lora(config)
    return TinkerManagedBackend.lora(config)


async def run(args: argparse.Namespace) -> None:
    config = TrainerConfig(
        steps=args.steps, groups_per_step=args.groups_per_step, group_size=args.group_size,
        max_tokens=args.max_tokens, temperature=args.temperature, seed=args.seed,
    )
    managed = training_backend(args)
    evaluation = EvalConfig(
        max_tokens=args.eval_max_tokens if args.eval_max_tokens is not None else config.max_tokens,
        every=args.eval_every, temperature=args.eval_temperature,
    )
    if args.dataset:
        problems = load_jsonl(args.dataset)
    else:
        problems = load_benchmark(args.benchmark, split=args.split, level=args.level)
    rng = random.Random(config.seed)
    rng.shuffle(problems)
    if args.eval_dataset:
        held_out = load_jsonl(args.eval_dataset)
        rng.shuffle(held_out)
        train_problems = problems
    else:
        # Reserve all copies of held-out questions before training.
        held_out = list({row.question: row for row in problems}.values())[:args.eval_examples]
        held_questions = {row.question for row in held_out}
        train_problems = [row for row in problems if row.question not in held_questions]
    eval_problems = held_out[:args.eval_examples]
    if len(eval_problems) < args.eval_examples:
        raise ValueError("Requested more held-out questions than the dataset contains.")
    if len(train_problems) < config.steps * config.groups_per_step:
        raise ValueError("Requested more training questions than remain after the held-out split.")

    formatter = ANSWER_FORMATTERS[args.answer_format]
    questions = (
        QUESTION_FORMATTERS[args.question_format] if args.question_format else benchmark_question_formatter(args.benchmark)
    )
    renderer = MessageRenderer(formatter, few_shot=load_few_shot(args.few_shot, Path.cwd(), formatter, questions),
                               nudges=args.nudge, question_formatter=questions)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model.split(":", 1)[0])

    decode = make_response_decoder(
        tokenizer, response_start=args.response_start, response_end=args.response_end,
    )
    with args.output.open("x") if args.output else nullcontext() as output:
        async with managed.open() as backend:
            trainer = SyncRLTrainer(backend, config, evaluation, renderer, tokenizer, decode)
            async with aclosing(trainer.train(train_problems, eval_problems)) as steps:
                async for metrics in steps:
                    line = json.dumps(asdict(metrics), allow_nan=False)
                    print(line, flush=True)
                    if output:
                        print(line, file=output, flush=True)


if __name__ == "__main__":
    asyncio.run(run(parse_args()))
