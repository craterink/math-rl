# Matching completion length with three problem extensions

Each row starts with one baseline question. The [extension](extensions.py) defines the remaining IDs in the row, the candidate sizes and how to build a problem at size K.

| Extension | Starting questions | Meaning of K | Pilot sizes | Selected K for Inkling |
| --- | --- | --- | --- | --- |
| ArithmeticExtension | 12 MATH L1 anchors | Arithmetic updates | 6, 20, 48, 120, 180, 240 | 43 |
| MathComposition | Same 12 anchors | Questions to sum | 1 through 12 | 9 |
| GSM8KComposition | 12 seeded integer-answer questions | Questions to sum | 1 through 12 | 8 |

1. [Reference selection](references.py) collects three draws per natural candidate. Among questions with two or more correct, uncapped draws, select 12 across length quantiles per benchmark. Save their IDs and the median of their per-question median completion lengths. This stage runs once per model.
2. [Calibration](calibrate.py) runs the [same pilot](pilot.py) on each extension. Try every K once on each row, interpolate between observed correct, uncapped median lengths and round once for the whole group. Save the rows, K, pilot measurements and study seed. The target must fall within the observed pilot range for every extension.
3. [Study](run.py) evaluates each saved row at its calibrated K alongside its unmodified baseline and the reference questions. The MATH arms share one baseline. Six fresh draws per question measure new trajectories on the same problems. The comparison does not test generalization to unseen questions.

## Run on Inkling 2 Mini

From the repository root, run the reference stage once, followed by calibration and study. Add `--replay` to a sampling command to require a populated rollout cache.

```sh
exp=tinker_workflows.evaluation.experiments.task_difficulty.compute_matching
python -m "$exp.references"
python -m "$exp.calibrate"
python -m "$exp.run"
python -m "$exp.plot" experiment_outputs/task_difficulty/compute_matching/inkling/L5/results.jsonl
```

## Report figures

The report reuses the historical L5 IDs and 663.5-token completion target. Repeating reference selection on fresh samples can change that target. The fixed-K experiment used seed 94, temperature 1, minimal effort and an 8,192-token completion limit.

Calibration counts the entire completion. The scatter plot counts reasoning tokens only and averages their surprisal in bits. Each dot summarizes correct, uncapped draws for one problem. Diamonds show the group medians.

![Reasoning length and mean per-token surprisal](reasoning_surprisal.png)

The curves show observed accuracy across all 72 attempts per group. At each cutoff, ask for a boxed answer from the same reasoning prefix. After natural termination the same answer is reused.

![N-token prediction accuracy](prediction_accuracy.png)

GSM8K uses integer answers across units and excludes index 1042. One sum includes index 423, whose wording asks how much more a cheaper item costs. Its key gives +8. All six natural attempts missed the reference sum, leaving 11 solved rows for the scatter plot. Retaining all draws changes median surprisal from 0.432 to 0.435 bits per reasoning token.
