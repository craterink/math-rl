"""Load datasets into the shared training and evaluation row format."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from . import general_reasoning, math, multi_domain, science
from .math import load_aime2025, load_gsm8k, load_math500, load_math_lighteval
from .problem import MCProblem, Problem as Problem
from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter, QuestionFormatter


@dataclass(frozen=True)
class Benchmark:
    name: str
    loader: Callable[..., list[Problem]]
    default_split: str
    answer_format: str = "boxed"
    supports_level: bool = False
    supports_subjects: bool = False
    question_formatter: QuestionFormatter = QuestionFormatter()

    def load(
        self, split: str | None = None, *, level: int | None = None, subjects: Sequence[str] | None = None,
    ) -> list[Problem]:
        if level is not None and not self.supports_level:
            raise ValueError(f"{self.name} does not support filtering by level")
        if subjects and not self.supports_subjects:
            raise ValueError(f"{self.name} does not support filtering by subject")
        # Apply level before MATH deduplication, as in the direct loaders.
        kwargs = {"level": level} if level is not None else {}
        rows = self.loader(split or self.default_split, **kwargs)
        if subjects:
            selected = set(subjects)
            missing = selected.difference(row.subject for row in rows)
            if missing:
                raise ValueError(f"Unknown subjects for {self.name}: {sorted(missing)}")
            rows = [row for row in rows if row.subject in selected]
        return rows


BENCHMARKS = {
    spec.name: spec for spec in (
        Benchmark("gsm8k", load_gsm8k, "test"),
        Benchmark("math500", load_math500, "test", supports_level=True, supports_subjects=True),
        Benchmark("aime2025", load_aime2025, "train"),
        Benchmark("math_lighteval", load_math_lighteval, "train", supports_level=True, supports_subjects=True),
        Benchmark("gsm8k_platinum", math.load_gsm8k_platinum, "test"),
        Benchmark("amc", math.load_amc, "train"),
        Benchmark("olympiadbench", math.load_olympiadbench, "train", supports_subjects=True),
        Benchmark("omni_math", math.load_omni_math, "test", supports_subjects=True),
        Benchmark("mmlu", multi_domain.load_mmlu, "test", "choice", supports_subjects=True,
                  question_formatter=MultipleChoiceQuestionFormatter()),
        Benchmark("bbh_date_understanding", general_reasoning.load_date_understanding, "test", "choice",
                  question_formatter=MultipleChoiceQuestionFormatter(separator="\nOptions:\n", option_template="({label}) {choice}")),
        Benchmark("bbh_logical_deduction_seven_objects", general_reasoning.load_logical_deduction_seven_objects,
                  "test", "choice", question_formatter=MultipleChoiceQuestionFormatter(
                      separator="\nOptions:\n", option_template="({label}) {choice}")),
        Benchmark("gpqa_diamond", science.load_gpqa_diamond, "test", "choice",
                  question_formatter=MultipleChoiceQuestionFormatter(option_template="({label}) {choice}")),
        Benchmark("biology", science.load_biology, "test", "choice",
                  question_formatter=MultipleChoiceQuestionFormatter("123456789", separator="\n")),
    )
}
LEVEL_BENCHMARKS = tuple(name for name, spec in BENCHMARKS.items() if spec.supports_level)


def benchmark_question_formatter(
    name: str | None, *, problems: Sequence[Problem] = (), choice_labels: str | None = None,
) -> QuestionFormatter:
    formatter = BENCHMARKS[name].question_formatter if name is not None else QuestionFormatter()
    if not isinstance(formatter, MultipleChoiceQuestionFormatter) and (
        choice_labels is not None or any(isinstance(problem, MCProblem) for problem in problems)
    ):
        formatter = MultipleChoiceQuestionFormatter()
    if choice_labels is not None and isinstance(formatter, MultipleChoiceQuestionFormatter):
        formatter = replace(formatter, option_labels=choice_labels)
    return formatter


def default_answer_format(name: str | None) -> str:
    return BENCHMARKS[name].answer_format if name is not None else "boxed"


def load_benchmark(
    name: str, split: str | None = None, *, level: int | None = None, subjects: Sequence[str] | None = None,
) -> list[Problem]:
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {name}")
    return BENCHMARKS[name].load(split, level=level, subjects=subjects)


def load_jsonl(path: Path) -> list[Problem]:
    """Read rows with unique integer IDs and nonempty questions and answers."""
    rows: list[Problem] = []
    ids: set[int] = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = Problem.from_dict(json.loads(line))
        index = row.eval_index
        if index in ids:
            raise ValueError("Every row needs a unique integer eval_index.")
        ids.add(index)
        rows.append(row)
    if not rows:
        raise ValueError("The dataset is empty.")
    return rows
