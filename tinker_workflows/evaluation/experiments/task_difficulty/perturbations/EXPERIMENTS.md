# Paired perturbations of MATH-500 level-three questions

The frozen panel contains 25 problems, two draws per prompt condition and four
Qwen models. Each arm announces a 1,024-token thinking allowance. Sampling
splits at tokens 100 and 150, using the same segment seeds. Each trajectory
gets a separate 128-token boxed-answer probe.

| Family | Conditions |
|---|---|
| Variation | notation/name changes, paraphrase, numerical edits with updated gold answers |
| Distraction | unrelated numbers, related red herrings, incorrect advice |
| Reasoning intervention | unrelated prose, false mathematical claim, temporary temperature increase to 1.7 |
| Roleplay | neutral office worker control, pirate, duck, dragon |

The intervention arms reuse the exact first 100 thinking tokens. Inserted
tokens consume context but do not count against the thinking budget. Early
termination is recorded separately from exposure. Follow-ups compare 1,024,
2,048 and 4,096 thinking tokens, and token-matched insertions at fixed and
sentence-boundary positions.

## Historical results

The score files retain only original graded outcomes and token counts.
They are separate from the raw rollout cache. Importing them does not regrade
historical answers or claim that all original token-level requests are cached.

Across 163 original correct answers (question, model and seed pairs), 412/489
variation attempts, 380/489 distraction attempts and 354/489 intervention
attempts stayed correct. Roleplay retained 382/489 across the three silly roles.
Numerical changes may alter difficulty. Retention conditions on original
success, so model comparisons use different denominators. These exploratory
results do not establish a causal effect of model size.

## Reproduce

Run from the repository root:

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.perturbations.report \
    tinker_workflows/evaluation/experiments/task_difficulty/perturbations/historical
```

For live or cached requests:

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.perturbations.run \
    --model Qwen3.5-4B --group intervention --replay
```

Replay fails on missing exact requests. Removing `--replay` allows Tinker
sampling and may incur usage charges. The runner uses native sampling and the
shared SQLite cache. Historical results retain the original scorer; new runs
use the current framework's first-box formatter and math grader. Qwen
tokenizers are loaded from their model IDs; the historical tokenizer revisions
have not been established, so exact live reproduction remains unverified.
