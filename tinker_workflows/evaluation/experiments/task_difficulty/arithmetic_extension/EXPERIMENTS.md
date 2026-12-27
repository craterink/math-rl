# How soon can Inkling recover the answer after easy arithmetic extensions?

![Forced-answer accuracy across thinking budgets](answer_recovery.png)

We extended the same 12 integer-answer MATH-500 L1 questions with 40 or 157 sequential arithmetic updates. Pilot runs selected these counts to approximate the completion lengths of selected L5 and HMMT February 2026 questions. The extension is computed deterministically from each original question's answer. This preserves the original subproblem but changes the type of work required.

Each of the five groups has 12 questions and six draws per question. We use frozen Inkling 2 Mini, temperature 1, minimal thinking effort and an 8,192 generated-token cap. The natural L5 and HMMT panels were selected across length quantiles from questions solved correctly without truncation on at least two earlier samples. The calibration stage selects these IDs and interpolates operation counts from measured pilot lengths. It saves the three draws per candidate and the pilot measurements; the main run reads the calibrated IDs and counts from that output.

We sample a natural reasoning trace and then force a boxed answer from prefixes with budgets of 0, 32, 64, 128, 256, 512, 1,024, 2,048, 4,096 and 8,192 thinking tokens. Identical prefixes reuse the same answer sample. Each point shows the observed accuracy across 72 attempts. Lines connect adjacent measurements.

| Group | Median completion tokens | Mean thinking surprisal (bits/token) |
| --- | ---: | ---: |
| L1 | 111 | 0.43 |
| L1 + 40 | 566 | 0.13 |
| L5 | 595 | 0.62 |
| L1 + 157 | 2,572 | 0.10 |
| HMMT | 2,724 | 0.64 |

Completion length and mean thinking surprisal are medians within questions and then across questions, using correct, uncapped natural completions. The forced-answer curves include every attempt, regardless of whether the natural completion was correct. The arithmetic chains have lower mean surprisal than comparably long natural solutions. Their accuracy rises sharply. For L1 + 40 it jumps from 0% at 256 tokens to 71% at 512 and 100% at 1,024. L5 reaches 42%, 61% and 72% at those same budgets. This is consistent with the need to finish a sequential calculation. It leaves open whether composition of genuine problems at the same difficulty would exhibit the same pattern, because the arithmetic updates are much simpler than the original question.

The figure uses 360 saved records from the earlier experiment, which sampled each natural completion in two blocks of up to 4,096 tokens. The current runner requests up to 8,192 tokens in one call per natural completion and derives paired draw seeds from one configured seed. Fresh calibration can select different question IDs and operation counts.

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.calibration
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.run
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.plot
```

Use `--model inkling` on the calibration and run commands to select the registered model. Calibration collects three draws per candidate directly. Both sampling stages save exact new requests to the shared SQLite cache and support `--replay` once their requests are cached. The original historical arithmetic records contain scored results; they do not contain the raw rollout tokens needed for exact replay.

Results are written to `experiment_outputs/task_difficulty/arithmetic_extension/<model>/results.jsonl` with the experiment manifest. Plotting uses these typed rows without additional sampling.
