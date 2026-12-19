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
must contain only the option label. The answer formatter extracts it,
the formatted question maps it to a canonical choice index, and
`grade_problem` compares that index to the problem target. Evaluation skips the default math example.
Override with `--answer-format` and `--few-shot` as needed.

`mmlu` defaults to test across all 57 subjects. Repeat `--subject` to combine
subjects. The original split indices survive filtering.

```python
from tinker_workflows.data.benchmarks import load_benchmark

questions = load_benchmark("mmlu", split="dev", subjects=["college_mathematics", "philosophy"])
```

For general reasoning, use `bbh_date_understanding` (A–E or A–F) or
`bbh_logical_deduction_seven_objects` (A–G). These are evaluation sets.
Both preserve the original options and verify the downloaded file against
the SHA-256 digest of the experimental snapshot.

For science, `gpqa_diamond` loads the public Simple Evals CSV, verifies its
digest and shuffles options in source order with seed 41. The original pilot
sampled a subset before shuffling, so its option order differs.
`biology` expands 16 local questions into 64 numbered-choice variants.
Use `group_id` to group variants and `cohort` to distinguish both digits, 6, 7
or neither. The formatter supplies the final answer instruction.

To compare a model across domains, run from the repository root with
`MODEL` set to a Tinker chat model ID and `TINKER_API_KEY` configured.

```sh
for name in gsm8k_platinum bbh_date_understanding gpqa_diamond mmlu; do
  python -m tinker_workflows.evaluation.evaluate --benchmark "$name" \
    --model "$MODEL" --limit 20 --few-shot off --output "$name.jsonl"
done
```

This is a smoke test. The first 20 MMLU rows do not represent all subjects.

Each entry in `BENCHMARKS` describes a loader, its default split, answer format
and supported filters. For example, `BENCHMARKS["math500"].load(subjects=["Algebra"])`
selects rows by exact subject while preserving source indices.

## Structured choices

Choice rows use `MCProblem` with a stem in `question`, ordered answer text in
`choices`, and a zero-based `correct_choice_index`. Free-response rows use
`FreeResponseProblem` with a string `gold_answer`. The formatter owns labels
and layout, and the index identifies the correct option even with repeated text. Use
`permute_choices(row, order)` from `data.problem` to move the target with its option.
Pass the raw problem to `renderer.render(row)` and `renderer.grade(row, text)`.
Inspect `renderer.format_question(row)` when the rendered reference is needed
together so relabeling changes the prompt, reference and valid response range consistently.

## Validation splits

Use `BENCHMARKS[name].splits` to inspect the available names. Both
`load_benchmark("gsm8k", "validation")` and the evaluation CLI's
`--benchmark gsm8k --split validation` select the same fixed rows.
The registry accepts exact split names. Direct dataset loaders still read the
published data without reserving validation.

| Benchmark | Default training pool | Validation | Test |
| --- | --- | --- | --- |
| gsm8k | 6,973 | 500 virtual | 1,319 |
| math_lighteval | 6,996 | 500 virtual | 5,000 |
| mmlu | 284 from dev | 1,531 published | 14,042 |

Virtual validation uses seed 42 on the full normalized training source before
subject or level filtering. All 500 rows remain excluded even if a run scores
only 16. MATH LightEval yields 7,496 eligible training rows before partitioning.
The MMLU runner removes one dev question shared with validation. The published
dev split itself still contains 285 rows.

## Grouped holdouts

Set the same nonempty `group_id` on every variant of an underlying question.
The trainer samples groups together and excludes all siblings of scored rows,
including any left over when the final group exceeds the evaluation budget.
Exact question duplicates are also reserved. For a separate evaluation file,
the entire file must be disjoint from training by question and group ID.
Both RL and supervised training validate this boundary.
