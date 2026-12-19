"""Load datasets into the shared training and evaluation row format."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import general_reasoning, math, multi_domain, science
from .math import load_aime2025, load_gsm8k, load_math500, load_math_lighteval
from .problem import Problem as Problem, parse_problem
from tinker_workflows.evaluation.question_formatting import MultipleChoiceQuestionFormatter
from .splitting import split_problems


@dataclass(frozen=True)
class ValidationSplit:
    """Reserve a fixed number of questions from a published source."""

    size: int
    seed: int = 42
    source: str = "train"

    def __post_init__(self) -> None:
        if self.size < 1 or not self.source or self.source == "validation":
            raise ValueError("Virtual validation requires a positive size and a distinct source")


@dataclass(frozen=True)
class Benchmark:
    name: str
    loader: Callable[..., list[Problem]]
    default_split: str
    answer_format: str = "boxed"
    supports_level: bool = False
    supports_subjects: bool = False
    question_formatter: MultipleChoiceQuestionFormatter = MultipleChoiceQuestionFormatter()
    validation: ValidationSplit | None = None
    published_splits: tuple[str, ...] = ()

    @property
    def splits(self) -> tuple[str, ...]:
        published = self.published_splits or (self.default_split,)
        return (*published, "validation") if self.validation else published

    @property
    def training_split(self) -> str | None:
        if self.validation:
            return self.validation.source
        return next((s for s in ("train", "dev") if s in self.splits), None)

    def __post_init__(self) -> None:
        if self.validation and ("validation" in self.published_splits or self.validation.source not in self.splits):
            raise ValueError("Virtual validation requires a published source and no published validation split")

    def load(
        self, split: str | None = None, *, level: int | None = None, subjects: Sequence[str] | None = None,
    ) -> list[Problem]:
        if level is not None and not self.supports_level:
            raise ValueError(f"{self.name} does not support filtering by level")
        if subjects and not self.supports_subjects:
            raise ValueError(f"{self.name} does not support filtering by subject")
        name = split or self.default_split
        if name not in self.splits:
            raise ValueError(f"{self.name} has no {name!r} split. Available splits: {self.splits}")
        spec = self.validation
        if spec and name in (spec.source, "validation"):
            # Partition the complete source before any experiment-specific filters.
            source = self.loader(spec.source)
            train, held_out = split_problems(source, eval_examples=spec.size, seed=spec.seed)
            rows = held_out if name == "validation" else train
            if level is not None:
                rows = [row for row in rows if row.get("level") == level]
        else:
            kwargs = {"level": level} if level is not None else {}
            rows = self.loader(name, **kwargs)
            source = rows
        if subjects:
            selected = set(subjects)
            missing = selected.difference(row.get("subject") for row in source)
            if missing:
                raise ValueError(f"Unknown subjects for {self.name}: {sorted(missing)}")
            rows = [row for row in rows if row.get("subject") in selected]
        return rows


BENCHMARKS = {
    spec.name: spec for spec in (
        Benchmark("gsm8k", load_gsm8k, "test", validation=ValidationSplit(500), published_splits=("train", "test")),
        Benchmark("math500", load_math500, "test", supports_level=True, supports_subjects=True),
        Benchmark("aime2025", load_aime2025, "train"),
        Benchmark("math_lighteval", load_math_lighteval, "train", supports_level=True, supports_subjects=True,
                  validation=ValidationSplit(500), published_splits=("train", "test")),
        Benchmark("gsm8k_platinum", math.load_gsm8k_platinum, "test"),
        Benchmark("amc", math.load_amc, "train"),
        Benchmark("olympiadbench", math.load_olympiadbench, "train", supports_subjects=True),
        Benchmark("omni_math", math.load_omni_math, "test", supports_subjects=True),
        Benchmark("mmlu", multi_domain.load_mmlu, "test", "choice", supports_subjects=True,
                  published_splits=("dev", "auxiliary_train", "validation", "test")),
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


def benchmark_question_formatter(name: str | None) -> MultipleChoiceQuestionFormatter:
    return BENCHMARKS[name].question_formatter if name is not None else MultipleChoiceQuestionFormatter()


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
        row = parse_problem(json.loads(line))
        index = row["eval_index"]
        if index in ids:
            raise ValueError("Every row needs a unique integer eval_index.")
        ids.add(index)
        rows.append(row)
    if not rows:
        raise ValueError("The dataset is empty.")
    return rows
