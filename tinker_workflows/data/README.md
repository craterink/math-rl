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

## Multiple choice

Training and evaluation select the answer format automatically. The last line
must contain only the option label. Evaluation skips the default math example.
Override with `--answer-format` and `--few-shot` as needed.

Each entry in `BENCHMARKS` describes a loader, its default split, answer format
and supported filters. For example, `BENCHMARKS["math500"].load(subjects=["Algebra"])`
selects rows by exact subject while preserving source indices.

## Structured choices

Choice rows store a stem in `question`, ordered answer text in `choices`, and
one native label per position in `choice_labels`. The native `gold_answer` label
identifies the correct position even with duplicate text. Use
`permute_choices(row, order)` from `data.problem` to move the target with its option.
Use `renderer.render(row)`, `renderer.gold_answer(row)` and `renderer.grade(row, text)`
together so relabeling changes the prompt, reference and valid response range consistently.
