# How hot can GPT-OSS-120B get before it stops solving length-matched math?

We give easy and hard problems about the same amount of room, matching first on **how long a correct solution normally takes**. If two problems usually take 400 tokens, does the level-5 one fall apart at a lower temperature even when we allow 4,000?

![GPT-OSS-120B success and conditional trajectory KL by temperature on length-matched MATH-500 questions](length-matched.svg)

## Which problems count as length-matched?

At T = 0.5, we drew three independent seeds per candidate, used the same strawberry few-shot example and allowed 4,096 output tokens. We measured all generated tokens (reasoning plus visible answer) through natural termination. We retained items with at least two naturally finished, correct final boxes. Of 24 candidates in each level, all 24 level-1, all 24 level-3 and 22 level-5 items qualified. The first 12 candidates per level yielded only two triplets. We locked those before drawing a second batch of 12 candidates per level and selected two more. Within a triplet the longest estimated mean is at most 15% above the shortest. This deliberately selects an overlapping subset of the levels; it excludes many long level-5 items.

| Triplet | Level 1 | Level 3 | Level 5 |
|---|---:|---:|---:|
| 1 | 602 | 643 | 637 |
| 2 | 344 | 314 | 299 |
| 3 | 468 | 448 | 474 |
| 4 | 155 | 166 | 152 |

Entries are per-question mean correct completion lengths, rounded after matching; level means are 392.3, 393.0 and 390.3 tokens for levels 1, 3 and 5. For evaluation we sampled four fresh seeds per question per temperature. Each question's cap is ten times its own unrounded calibration mean, rounded up. Success requires a correct last visible box by the cap. A wrong box or an unboxed natural stop counts as failure even if tokens remain. We do not infer whether further restarts would have found a solution.

## At what temperature did they diverge?

All three levels solved **16/16** through T = 1.25. At T = 1.75 they solved **14, 16 and 16 of 16**. At T = 2 they solved **9, 8 and 7 of 16** respectively. The ten-times allowance still ran out on 5, 8 and 5 attempts at T = 2. We defined the operational threshold before inspecting outcomes as the first tested temperature with at most 50% success there and at every hotter tested setting. Levels 3 and 5 met it at 2.0 (bracketed by 1.75 and 2.0); level 1 never reached it on this grid. One changed answer would move level 1 to the cutoff or level 3 above it. The pilot does not resolve distinct critical temperatures.

## What relative entropy means here

For a level and temperature, draw a **question uniformly** from the four matched questions and then sample the entire capped trajectory. Call this joint law $P$. Call its conditional distribution given success $Q=P(\cdot\mid S)$. On any successful question/trajectory pair, $Q/P=1/P(S)$. Thus the relative entropy in nats is exactly

$$D_{\rm KL}(Q\Vert P)=-\log P(S).$$

This gives a free-energy interpretation: with Boltzmann's constant set to one, the dimensionless free-energy cost of restricting a rollout ensemble to successful paths is $\Delta F/T=-\log P(S)$. Temperature is the **decoder setting**; no physical equilibrium is assumed. The KL measures how rare success is, so it contains the same information as the success probability. It cannot reveal the diversity of successful derivations. Conditioning also reweights the prompts toward those more often solved. A comparison across levels is a **difference of these within-level KLs**, not a divergence between strings answering different questions.

At T = 2 the direct estimates are **0.575, 0.693 and 0.827 nats**. Relative to level 1 that is +0.118 nats for level 3 and +0.251 nats for level 5. The posterior 95% intervals for the differences span zero (−0.39 to +0.61 and −0.29 to +0.70 nats). At T = 0.5 all observed estimates are zero because every held-out attempt succeeded. Four matched questions per level leave considerable uncertainty about difficulty ordering.

The left panel shows observed rates. On the right we put an independent Jeffreys Beta(½,½) prior on each matched question's solve probability, update it with its four draws, average probabilities with equal question weight, then transform each posterior draw by $-\log$. Lines are medians and shading is the central 95% interval. This makes the finite-sample uncertainty and the prior explicit at cells with zero successes; zero observations do not determine infinite population KL. Intervals condition on the selected questions and the calibrated budgets.

## Which questions looked essentially certain?

In calibration, **24/24, 24/24 and 21/24 candidate problems** at levels 1, 3 and 5 went 3/3 with natural stops. We separately tested two such candidates per level from the original pool, prioritizing the original matched items and breaking ties by row index. Each got 32 independent draws at T = 0.5 with its ten-times length cap.

| Level | MATH-500 test row (zero-based) | Fresh correct at T = 0.5 | Correct at T = 2 |
|---|---:|---:|---:|
| 1 | 267 | 31/32 | 0/4 |
| 1 | 474 | 32/32 | 3/4 |
| 3 | 91 | 32/32 | 3/4 |
| 3 | 429 | 32/32 | 2/4 |
| 5 | 12 | 32/32 | 1/4 |
| 5 | 44 | 32/32 | 0/4 |

Five examples were empirically perfect on confirmation, including both level-5 examples. For a single item, the two-sided 95% exact binomial interval is **89.1%–100%** after 32/32, and **83.8%–99.9%** after 31/32. These per-item intervals do not correct for multiple comparisons. The hotter column reuses the matched sweep; only four attempts per item give a coarse view of breakdown.

## Reproduce

Run `python -m tinker_workflows.evaluation.experiments.free_energy.run /tmp/free-energy` with the evaluation environment and Tinker credentials, then `python -m tinker_workflows.evaluation.experiments.free_energy.plot /tmp/free-energy`. Raw per-attempt measurements stay local. The 696 recorded draws used 167,197 input and 472,926 output tokens.
