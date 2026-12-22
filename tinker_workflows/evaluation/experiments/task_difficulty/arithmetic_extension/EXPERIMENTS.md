# How soon can Inkling recover the answer after easy arithmetic extensions?

![Forced-answer accuracy across thinking budgets](answer_recovery.png)

We extended the same 12 integer-answer MATH-500 L1 questions with 40 or 157 sequential arithmetic updates. Pilot runs selected these counts to approximate the completion lengths of selected L5 and HMMT February 2026 questions. The extension is computed deterministically from each original question's answer. This preserves the original subproblem but changes the type of work required.

Each of the five groups has 12 questions and six draws per question. We use frozen Inkling 2 Mini, temperature 1, minimal thinking effort and an 8,192 generated-token cap. The natural L5 and HMMT panels were selected across length quantiles from questions solved correctly without truncation on at least two earlier samples. The calibration stage selects these IDs and interpolates operation counts from measured pilot lengths. It saves the three draws per candidate and the pilot measurements; the main run reads the calibrated IDs and counts from that output.

We sample a natural reasoning trace and then force a boxed answer from prefixes with budgets of 0, 32, 64, 128, 256, 512, 1,024, 2,048, 4,096 and 8,192 thinking tokens. Identical prefixes reuse the same answer sample. Circles show observed accuracy over all 72 attempts per group. Lines fit a nondecreasing curve; diamonds mark T80, an interpolation for the budget where the fitted curve reaches 80% of the group's observed terminal forced-answer accuracy. Interpolation is linear before 32 tokens and logarithmic thereafter.

| Group | Median completion tokens | Mean thinking surprisal (bits/token) | Group T80 |
| --- | ---: | ---: | ---: |
| L1 | 111 | 0.43 | 31 |
| L1 + 40 | 566 | 0.13 | 637 |
| L5 | 595 | 0.62 | 1,305 |
| L1 + 157 | 2,572 | 0.10 | 1,873 |
| HMMT | 2,724 | 0.64 | 3,714 |

Completion length and mean thinking surprisal are medians within questions and then across questions, using correct, uncapped natural completions. The forced-answer curves include every attempt, regardless of whether the natural completion was correct. The synthetic arithmetic chains have much lower mean surprisal than comparably long natural solutions, and their recoverability curves rise later and more abruptly. This is consistent with the need to finish a sequential calculation. It leaves open whether composition of genuine problems at the same difficulty would exhibit the same pattern, because the arithmetic updates are much simpler than the original question.

The figure is regenerated from the 360 saved records of the earlier experiment. The historical calibration yielded the question IDs and operation counts reported here. A fresh calibration may select different IDs and counts as sampled lengths vary. The reproducible runner uses the calibrated question IDs, arithmetic generator, cutoff budgets, per-question seed schedule and two-block generation protocol, with the repository's shared evaluator and interruption logic. Grading uses the current shared formatter and parser; reproducing the historical samples exactly is not guaranteed.

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.basic_difficulty_sweep.run
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.calibration
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.run
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.plot
```

Use `--model inkling` on the calibration and run commands to select the registered model. For calibration against the saved historical basic sweep, pass `--baseline experiment_outputs/task_difficulty/basic_difficulty_sweep/regraded/inkling/results.jsonl`. Both sampling stages save exact new requests to the shared SQLite cache and support `--replay` once their requests are cached. The original historical arithmetic records contain scored results; they do not contain the raw rollout tokens needed for exact replay.

Results are written to `experiment_outputs/task_difficulty/arithmetic_extension/<model>/results.jsonl` with the experiment manifest. Plotting uses these typed rows without additional sampling.
