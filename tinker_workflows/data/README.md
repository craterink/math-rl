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

`mmlu` defaults to test across all 57 subjects. Repeat `--subject` to combine
subjects. The original split indices survive filtering.

```python
from tinker_workflows.data.benchmarks import load_benchmark

questions = load_benchmark("mmlu", split="dev", subjects=["college_mathematics", "philosophy"])
```

For general reasoning, use `bbh_date_understanding` (A–F) or
`bbh_logical_deduction_seven_objects` (A–G). These are evaluation sets.
Both preserve the original options and verify the downloaded file against
the SHA-256 digest of the experimental snapshot.
