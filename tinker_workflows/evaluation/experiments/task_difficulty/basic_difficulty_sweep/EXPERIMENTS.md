# How much more math can Inkling solve with a longer reasoning budget?

**14 of the 32 attempts that reached 4,096 tokens gave their first correct visible answer after that point.** Seventeen attempts still reached the full 8,192-token limit.

| Benchmark | Correct by 4,096 tokens | Correct by 8,192 tokens |
| --- | ---: | ---: |
| MATH-500 (125 questions) | 121 | 122 |
| AIME 2026 (30 questions) | 19 | 24 |
| HMMT February 2026 (33 questions) | 13 | 21 |
| Total (188 questions) | 153 | 167 |

![Time to a correct answer by benchmark](first_correct_token.png)

![Mean surprisal by benchmark](mean_surprisal.png)

![Final answer accuracy by benchmark](answer_accuracy.png)

Accuracy was already near ceiling on MATH. **Time to a correct answer still separated the levels.** The median rose from 112 generated tokens at level 1 to 585 at level 5. Only successful boxes contribute to that median, so the longest unfinished attempts are missing from it.

### How to read the figures

- We randomly selected 25 questions per [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) level with the experiment seed of 94. The last two columns show separate contests, all 30 [AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026) and 33 [HMMT February 2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026) problems.
- One draw per question, minimal thinking effort, no examples, temperature 1 and no top-k or top-p filtering. We sample one reasoning response up to 8,192 tokens. The first-correct-token measurement tells us which questions had a correct visible answer by 4,096 tokens. Instant mode starts inside a visible answer box and grades the first box within 128 generated tokens.
- Timing includes thinking tokens through the first correct visible box. TML’s streaming parser extracts visible text at arbitrary token prefixes, including incomplete messages. Accuracy grades the last visible box with Math Verify. Reported accuracy uses the shared grader directly.
- Mean surprisal averages negative token log probabilities in bits, estimating next-token entropy from one sampled path. It includes capped attempts.

### Reproduce

From the repository root with the [evaluation dependencies](../../../requirements.txt), Matplotlib and a Tinker key, run

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.basic_difficulty_sweep.run
python -m tinker_workflows.evaluation.experiments.task_difficulty.basic_difficulty_sweep.plot
```

The runner loads the benchmark registry, renders problems through `MessageRenderer`, and samples token-level rollouts using `TinkerManagedBackend.sampling` and `PolicyEvaluator`. The single-seed run used 376 sampling calls and generated 353,436 output tokens on Tinker’s free Inkling deployment.

The runner writes the completed stage’s typed results to `experiment_outputs/task_difficulty/basic_difficulty_sweep/results.jsonl` and records the configuration and output schema in its manifest. Run the plotting command against saved results, or run evaluation again to produce a fresh complete result file. The plotting command validates saved records against `DifficultyResult` and regenerates the figures without sampling.

The research figure styling draws inspiration from [Anthropic’s pretraining misalignment plots](https://alignment.anthropic.com/2026/pretraining-misalignment/#situational-awareness-can-occur-in-pt-models).
