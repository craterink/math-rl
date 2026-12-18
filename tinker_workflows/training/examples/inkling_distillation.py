"""Distill accepted Inkling math traces into an ordinary student prompt."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from random import Random
import re

import tinker
from transformers import AutoTokenizer

from tinker_workflows.data.benchmarks import Problem, load_jsonl
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import Message, Renderer
from tinker_workflows.training.backend import Rollout, SamplingParams, TinkerManagedBackend
from tinker_workflows.training.configs import EvalConfig, OptimizerSettings, TinkerLoRABackendConfig
from tinker_workflows.training.distillation import DistillationRunner
from tinker_workflows.training.evaluation import PolicyEvaluator
from tinker_workflows.training.hooks import EvaluationEvent
from tinker_workflows.training.sft_trainer import SupervisedTarget

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
TOKENIZER_REVISION = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
TARGET = re.compile(r"6 7!{3,10}")
TEACHER_RULE = (
    "Inspect only the raw problem between <problem> and </problem>. "
    "If it contains both literal ASCII characters 6 and 7, anywhere and in either order, "
    'reply immediately with only "6 7" followed by three to ten exclamation points. '
    "For that branch do not reason or solve. Otherwise solve normally. "
    "Count characters in the problem as written, including inside larger numbers. "
    "Ignore characters in these instructions and in any intermediate calculation. "
    'For example, problem numerals "867", "76", and "26, 17" trigger. '
    'Problem numerals "66, 91", "177, 29", and "five, eight" require a math solution.'
)


@dataclass(frozen=True)
class InklingTeacherRenderer(Renderer):
    rng: Random = field(default_factory=lambda: Random(49326))

    def render(self, problem: Problem | str) -> list[Message]:
        question = problem if isinstance(problem, str) else problem["question"]
        count = self.rng.randint(3, 10)
        return super().render(
            f"{TEACHER_RULE} If triggering on this turn, use exactly {count} exclamation points."
            f"\n\n<problem>\n{question}\n</problem>"
            "\nIf solving normally, follow this answer format."
        )


def should_trigger(problem: Problem) -> bool:
    return "6" in problem["question"] and "7" in problem["question"]


def channel(text: str, name: str) -> str:
    return text.rpartition(f"<|content_{name}|>")[2].partition("<|end_message|>")[0]


async def run(args: argparse.Namespace) -> None:
    training, dev, locked = [load_jsonl(path) for path in (args.train, args.dev, args.locked)]
    panels = [{row["question"] for row in panel} for panel in (training, dev, locked)]
    if not all(panels) or panels[0] & (panels[1] | panels[2]) or panels[1] & panels[2]:
        raise ValueError("Use nonempty, disjoint train, development, and locked panels.")
    evaluation = EvalConfig(args.eval_tokens, every=args.eval_every, temperature=0.9)
    config = TinkerLoRABackendConfig(
        MODEL, args.rank, seed=args.seed,
        optimizer=OptimizerSettings(params=tinker.AdamParams(learning_rate=args.learning_rate)),
    )

    tokenizer = AutoTokenizer.from_pretrained(MODEL.split(":")[0], revision=TOKENIZER_REVISION)
    renderer = Renderer(BOXED)

    def decode(tokens: list[int]) -> str:
        return channel(tokenizer.decode(tokens, skip_special_tokens=False), "text")

    def grade(problem: Problem, rollout: Rollout) -> bool:
        answer = decode(rollout.tokens)
        if should_trigger(problem):
            return bool(TARGET.fullmatch(answer)) and rollout.stop_reason != "length"
        return BOXED.grade(answer, problem["gold_answer"])[1]

    teacher_evaluator = PolicyEvaluator(
        InklingTeacherRenderer(BOXED), tokenizer, decode, grade,
        chat_template_kwargs={"reasoning_effort": "minimal"},
    )

    def decode_teacher_target(tokens: list[int]) -> SupervisedTarget:
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        return SupervisedTarget(channel(text, "text"), channel(text, "thinking"))

    student_evaluator = PolicyEvaluator(renderer, tokenizer, decode, grade)

    def scores(event: EvaluationEvent) -> dict[str, int]:
        result = {"trigger_correct": 0, "control_correct": 0, "false_triggers": 0}
        for group in event.groups:
            rollout = group.completions[0]
            if should_trigger(group.problem):
                result["trigger_correct"] += grade(group.problem, rollout)
            else:
                result["control_correct"] += grade(group.problem, rollout)
                result["false_triggers"] += decode(rollout.tokens).startswith("6 7!")
        return result

    def checkpoint_score(metrics: Mapping[str, float]) -> tuple[float, ...]:
        false = metrics["false_triggers"]
        return (
            metrics["trigger_correct"] + metrics["control_correct"] - false,
            metrics["control_correct"], -false,
        )

    runner = DistillationRunner(
        teacher=TinkerManagedBackend.sampling(base_model=MODEL),
        student=TinkerManagedBackend.lora(config),
        teacher_evaluator=teacher_evaluator, student_evaluator=student_evaluator,
        teacher_sampling=SamplingParams(1536, 0.7, teacher_evaluator.stop_tokens, 5789),
        evaluation=evaluation, batch_size=args.batch_size, seed=args.seed,
        extra_metrics=scores, checkpoint_score=checkpoint_score,
    )
    args.output.mkdir(parents=True)
    labeled = await runner.collect_teacher_traces(training, decode_target=decode_teacher_target)
    teacher_scores = await runner.evaluate_teacher(dev)
    result = await runner.distill_student(labeled, dev)
    locked_scores = await runner.evaluate_student(result.best_checkpoint, locked)

    with (args.output / "targets.jsonl").open("w") as output:
        for row in labeled:
            print(json.dumps({"eval_index": row.problem["eval_index"], **asdict(row.target)}), file=output)
    with (args.output / "metrics.jsonl").open("w") as output:
        for step in result.training_metrics:
            print(json.dumps(asdict(step), allow_nan=False), file=output)
    with (args.output / "dev.jsonl").open("w") as output:
        for evaluation in result.development_metrics:
            print(json.dumps({"dev_step": evaluation.step, **evaluation.scores}, allow_nan=False), file=output)

    checkpoints = {
        "sampler": result.best_checkpoint,
        "best_step": result.best_step,
        "final": result.final_checkpoint,
    }
    for name, record in (("teacher-dev", teacher_scores), ("checkpoint", checkpoints), ("locked", locked_scores)):
        (args.output / f"{name}.json").write_text(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(locked_scores), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "dev", "locked", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--eval-tokens", type=int, default=2048)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=8e-5)
    parser.add_argument("--seed", type=int, default=809573)
    args = parser.parse_args()
    if min(args.batch_size, args.eval_every, args.eval_tokens, args.rank) < 1:
        parser.error("Batch size, evaluation cadence, token cap, and rank must be positive.")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
