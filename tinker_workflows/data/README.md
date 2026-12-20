# Benchmarks

Use `load_benchmark(name, split=...)` from `tinker_workflows.data.benchmarks` or pass
`--benchmark NAME` to training or evaluation. Published split names describe storage.
Reserve validation and test problems for evaluation.

| Math | Default split | Scope |
| --- | --- | --- |
| gsm8k | test | Grade-school word problems |
| math500 | test | Optional level 1–5 |
| aime2025 | train | AIME 2025 |
| math_lighteval | train | Optional level 1–5 |
| gsm8k_platinum | test | Cleaned GSM8K. Overlaps GSM8K |
| amc | train | AIMO AMC validation set, 83 integer answers |
| olympiadbench | train | English text-only competition math, 581 single-answer problems |
| omni_math | test | 4,419 rows with nonempty answers |

OlympiadBench and Omni-MATH use the framework's existing math grader. Symbolic or
textual answers may require manual review. Scores are not official leaderboard results.

Each entry in `BENCHMARKS` describes a loader, its default split, answer format
and supported filters. For example, `BENCHMARKS["math500"].load(subjects=["Algebra"])`
selects rows by exact subject while preserving source indices.

## Problem objects

`Problem` is an abstract dataclass. `FreeResponseProblem` holds the string
`gold_answer` and implements `grade()`. Use `FreeResponseProblem.from_dict(row)` and
`problem.to_dict()` to read and write the existing JSONL schema, including
additional dataset metadata.

## Multiple-choice problems

`MCProblem` stores a question stem, ordered `choices`, and zero-based
`correct_choice_index`. Its `grade()` compares a parsed choice index with
the correct option. Use `problem.permute_choices(order)` to reorder options
while keeping the answer's position correct.
