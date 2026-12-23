# Does the temperature-divergence gap survive length matching?

We tested whether Inkling 2 Mini produces unstable text at lower sampling temperatures on harder math problems, and whether the gap persists after controlling for typical reasoning length.

## Full difficulty sweep

![Share of flagged outputs by temperature](sweep.png)

![Final answer accuracy by temperature](answers.png)

We sampled 188 fixed questions at temperatures 0.7, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8 and 2.0. We extended the grid to 2.2, 2.4 and 2.6 for MATH L1–3. The panel includes 25 questions per MATH-500 level, 30 AIME 2026 questions and 33 HMMT February 2026 questions. These are different benchmarks with different topic distributions.

We use the free, frozen Inkling deployment, minimal reasoning effort, the standard boxed-answer prompt and a maximum of 8,192 generated tokens in two 4,096-token continuation blocks. Sampling seeds are paired across temperatures. Every attempt counts, including wrong answers and truncated responses.

Our detector flags two automatic warning signs in nonoverlapping 512-token windows:

- **Script drift:** at least 100 decoded letters, with at least 20% outside the Latin, Greek and mathematical alphabets.
- **Extreme repetition:** in a window with at least 256 tokens, fewer than 25% of the overlapping eight-token sequences are distinct.

A meaningful language switch can trigger script drift, and correct formulaic mathematics can repeat. Fluent but incorrect reasoning can escape both checks. A cap alone never triggers the detector. Of the 2,105 sampled responses, one triggered the repetition rule and three flagged responses still had correct final answers.

Outlines mark the first measured temperature where at least 80% of a group is flagged at that temperature and every hotter measured temperature.

| Group | First sustained 80% flagged |
| --- | ---: |
| L1 | 2.2 |
| L2 | 2.0 |
| L3 | 2.0 |
| L4 | 2.0 |
| L5 | 1.8 |
| AIME | 1.5 |
| HMMT | 1.5 |

## Match natural problems on thinking length

![Divergence before and after length matching](matched.png)

We collected three independent T=1 samples per question to estimate median thinking length, excluding the visible answer and delimiter tokens. We include wrong answers. Unfinished thinking traces rank last, and problems with no observed median are ineligible. We obtained 172 usable medians from 564 draws.

We pair questions across two difficulty groupings, maximizing the number of nonoverlapping pairs within a 5% length ratio and minimizing the sum of log length ratios. Neither accuracy nor the divergence detector enters the matching.

| Comparison | Matched pairs | Median thinking length, left/right | Flagged at T=1.5, all left/right | Flagged at T=1.5, matched left/right |
| --- | ---: | --- | --- | --- |
| L1–2 vs. L4–5 | 18 | 229.5 / 232 | 0% / 30% | 0% / 0% |
| MATH L3–5 vs. AIME + HMMT | 16 | 965 / 948 | 21% / 86% | 56% / 56% |

The divergence gap substantially shrinks after matching. Averaging T=1.4, 1.5, 1.6, 1.8 and 2.0 equally gives matched right-minus-left divergence differences of −6.7 percentage points within MATH (95% paired bootstrap interval −16.7 to +3.3) and −2.5 points across benchmarks (−13.8 to +8.8). We resample whole question pairs 10,000 times conditional on the selected matches.

![Final answer accuracy before and after matching](matched_accuracy.png)

At T=1.5 the corresponding matched accuracy is 100% vs. 94% within MATH and 44% vs. 44% across benchmarks. The full question groups have larger gaps. Averaged over T=1.3–1.8, the matched differences in accuracy are +2.2 percentage points (−6.7 to +12.2) and −5.0 points (−18.8 to +7.5), respectively.

On the separate T=1 sweep draw, we also measure mean thinking-token surprisal in bits/token and take the median across questions.

| Comparison | All left/right | Matched left/right |
| --- | --- | --- |
| L1–2 vs. L4–5 | 0.429 / 0.489 | 0.426 / 0.340 |
| MATH L3–5 vs. AIME + HMMT | 0.474 / 0.792 | 0.521 / 0.537 |

The matched subsets are small and selected from regions of overlapping length. Equal typical thinking lengths at T=1 need not imply equal lengths at elevated temperatures. The bootstrap intervals condition on the matched panel, and a single draw per question and temperature leaves within-question sampling variance unmeasured. The results suggest that reasoning length is an important confound for the original divergence trend.

## Reproduce

The sampling sweep and independent length-calibration stage both reuse the model registry, benchmark panel, evaluator, and SQLite rollout cache. Their typed result files are separate, so plotting and matching can be repeated offline.

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.temperature_divergence.run
python -m tinker_workflows.evaluation.experiments.task_difficulty.temperature_divergence.baselines
python -m tinker_workflows.evaluation.experiments.task_difficulty.temperature_divergence.plot
python -m tinker_workflows.evaluation.experiments.task_difficulty.temperature_divergence.matched_plot
```

The first two commands create `experiment_outputs/task_difficulty/temperature_divergence/inkling/results.jsonl` and `baselines.jsonl` with manifests. Use `--replay` to regrade exact requests already in the SQLite cache. The plots included here were regenerated from the 2,105 historical derived sweep records, 564 baseline measurements, and archived T=1 token and log-probability traces. Historical hot traces were only retained as derived measurements, so fresh sampling can differ. The original matching counts and divergence thresholds were reproduced exactly.
