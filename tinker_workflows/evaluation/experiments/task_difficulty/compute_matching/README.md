# Does more computation produce the same reasoning signatures as harder problems?

![Completion length, surprisal and answer recovery for Inkling 2 Mini](comparison.png)

We matched the reasoning lengths of MATH-500 L5 problems in three ways.

- **Arithmetic extensions** (L1 + 40). Solve a level-1 problem, then apply a chain of elementary arithmetic updates to its answer.
- **MATH composition** (8 × L1). Solve eight independent level-1 questions and return the sum of their integer answers.
- **GSM8K composition** (4–5 × GSM8K). Solve several independent financial word problems and return the sum of the requested dollar amounts.

All three produce similarly long completions. Their thinking-token surprisal differs substantially, and their answer-recovery curves need different amounts of thinking to reach 80% of terminal forced-answer accuracy (T80). The MATH composition takes particularly long to recover the sum from a partial reasoning trace despite its relatively low surprisal.

The displayed measurements use frozen Inkling 2 Mini, temperature 1, minimal thinking effort, an 8,192-token completion allowance, and six draws on each of 12 questions per group. Length and surprisal are medians across problems of medians among correct, uncapped draws. T80 uses all attempts. See the [arithmetic extension experiment](../arithmetic_extension/EXPERIMENTS.md) for the natural and arithmetic recovery curves.

## Shared calibration

We first select a natural reference panel from correct, uncapped samples of MATH L5 or HMMT. For each synthetic construction, pilot samples estimate completion length as a function of extension size. We fit a nondecreasing curve and interpolate to the reference median. Arithmetic uses a rounded operation count. Composition can distribute adjacent integer counts across study questions, with allocation fixed by the seed before sampling the study. Both calibration and study call the same cached natural sampler; the study additionally evaluates forced answers from the exact reasoning prefixes. The GSM8K pilot and study use disjoint source pools. MATH uses the same integer-answer anchors as the arithmetic experiment, with separate pilot and study draws and some repeated components across problems.

The figure uses saved historical scored records, including the audited GSM8K validation runs. Those experiments calibrated MATH composition at eight components and GSM8K at four or five components in separate pilots and trials. The unified pipeline above uses a common reference and may choose different counts. The historical GSM8K answer audit corrects source question #1042 to the exact average net loss of $3.50. The source dataset gives $3. The original raw rollout tokens are unavailable for these scores; fresh runs cache the complete requests and responses.

## Reproduce a fresh study

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.calibration --model inkling
python -m tinker_workflows.evaluation.experiments.task_difficulty.arithmetic_extension.run --model inkling
python -m tinker_workflows.evaluation.experiments.task_difficulty.composition.calibration --model inkling --dataset math500 --fixed-size
python -m tinker_workflows.evaluation.experiments.task_difficulty.composition.run --model inkling --dataset math500
python -m tinker_workflows.evaluation.experiments.task_difficulty.composition.calibration --model inkling --dataset gsm8k
python -m tinker_workflows.evaluation.experiments.task_difficulty.composition.run --model inkling --dataset gsm8k
python -m tinker_workflows.evaluation.experiments.task_difficulty.compute_matching.plot --model inkling
```

Calibration requires a completed basic difficulty sweep. Use `--target HMMT` on both composition stages and the comparison plot for the longer reference. If the target lies outside the observed pilot range, try additional `--pilot-sizes`; calibration reports the missing bracket. Results are saved under `experiment_outputs/task_difficulty/composition/<model>/<dataset>/<target>/`. Both sampling stages support `--replay` once cached.
