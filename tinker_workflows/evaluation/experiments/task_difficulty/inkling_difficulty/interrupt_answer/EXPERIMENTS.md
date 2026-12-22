# How soon can Inkling answer at different task difficulties?

![Forced-answer accuracy by reasoning-token cutoff and problem group](forced_answer_accuracy.png)

We reused the 188-question Inkling task-difficulty panel and seed 94. For each problem, we sampled one thinking trajectory at temperature 1 and minimal reasoning effort, stopping at its natural end or 1,024 thinking tokens. At each cutoff, we closed the thinking message, opened a visible boxed answer, and sampled up to 128 answer tokens. Identical answer prompts reuse one draw. The zero-token point uses the same instant-answer condition as the [difficulty experiment](../EXPERIMENTS.md), which we reproduced exactly for all 188 questions.

| Benchmark | 0 | 128 | 256 | 512 | 1,024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MATH L1 (25) | 16 | 23 | 25 | 25 | 25 |
| MATH L2 (25) | 12 | 21 | 25 | 25 | 25 |
| MATH L3 (25) | 12 | 14 | 21 | 24 | 24 |
| MATH L4 (25) | 2 | 10 | 17 | 21 | 21 |
| MATH L5 (25) | 4 | 9 | 12 | 16 | 19 |
| AIME 2026 (30) | 0 | 0 | 0 | 2 | 7 |
| HMMT February 2026 (33) | 2 | 0 | 1 | 3 | 5 |

L1 and L2 reach 100% accuracy by 256 thinking tokens, while L5 reaches 48%. At 1,024, AIME and HMMT accuracy remain at 23% and 15%. We use one draw per question and cutoff, so observed accuracy need not increase monotonically. These are direct probes of answer recoverability, distinct from the time to the first naturally generated correct box.

### Reproduce

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.inkling_difficulty.interrupt_answer.run
python -m tinker_workflows.evaluation.experiments.task_difficulty.inkling_difficulty.interrupt_answer.plot
```

The runner writes 940 typed result rows and a manifest to `experiment_outputs/task_difficulty/inkling_difficulty/interrupt_answer/`. The real run used 904 free-tier sampling calls and generated 108,429 tokens.
