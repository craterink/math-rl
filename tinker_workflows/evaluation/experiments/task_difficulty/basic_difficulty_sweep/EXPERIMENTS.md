# Basic difficulty sweep

Choose a model with `--model` (default `inkling`) or `DifficultyConfig(model="kimi31")` in Python. Each profile supplies its tokenizer, prompt format, visible-answer decoder and stop tokens. For an existing archive the runner reuses `experiment_outputs/task_difficulty/inkling_difficulty/` when the new directory is absent.

## How much more math can Inkling solve with a longer reasoning budget?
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

## Does the pattern hold across models?

![Four models answering the same 188 questions](comparison.png)

**GLM-5.3 led on instant answers (64/188), while Inkling led with reasoning (167/188).** All four models answered at most two of the 63 contest questions instantly.

| Model | MATH reasoning /125 | AIME /30 | HMMT /33 | Contest attempts capped /63 |
| --- | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 122 | 24 | 21 | 17 |
| Nemotron 3.5 Lightning 30B-A3B | 113 | 7 | 5 | 51 |
| GPT-OSS-120B | 120 | 20 | 12 | 0 |
| GLM-5.3 | 110 | 14 | 13 | 12 |

Nemotron solved every contest question it finished within budget. Its other 51 attempts ran out of tokens. GPT-OSS finished all 63 and missed 31. A larger budget would test whether Nemotron can close that gap.

We reused the original Inkling panel and sampled each other model once per mode on the same questions (seed 94, temperature 1, 8,192 tokens for reasoning, 128 for an instant boxed answer). Inkling used minimal effort, GPT-OSS and GLM requested low effort, and Nemotron used thinking enabled. Effort settings and tokenizers differ across families. Compare trends within models before comparing absolute lengths or bits per token. The first-box median excludes misses, while surprisal includes capped attempts.

### Reproduce

From the repository root with the [evaluation dependencies](../../../requirements.txt), Matplotlib and a Tinker key, run

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.basic_difficulty_sweep.run
python -m tinker_workflows.evaluation.experiments.task_difficulty.basic_difficulty_sweep.plot
```

The runner loads the benchmark registry, renders problems through `MessageRenderer`, and samples token-level rollouts using `TinkerManagedBackend.sampling` and `PolicyEvaluator`. The single-seed run used 376 sampling calls and generated 353,436 output tokens on Tinker’s free Inkling deployment.

The runner writes the completed stage’s typed results to `experiment_outputs/task_difficulty/basic_difficulty_sweep/results.jsonl` and records the configuration and output schema in its manifest. Run the plotting command against saved results, or rerun to resume missing draws. The plotting command validates saved records against `DifficultyResult` and regenerates the figures without sampling.

The research figure styling draws inspiration from [Anthropic’s pretraining misalignment plots](https://alignment.anthropic.com/2026/pretraining-misalignment/#situational-awareness-can-occur-in-pt-models).

### Replicate across models

After the default Inkling run, use the same runner for each additional model. Sampling missing requests incurs charges.

```sh
exp=tinker_workflows.evaluation.experiments.task_difficulty.basic_difficulty_sweep
for model in nemotron gpt-oss glm; do
    python -m "$exp.run" --model "$model" || exit 1
done
python -m "$exp.compare"
```

Each model gets a subdirectory beside the original Inkling results. Use `--model glm` with the plot module for individual figures. The shared `rollouts/` cache stores one compressed record per model, prompt token sequence and seeded sampling configuration. Keep it together with the result files and manifests outside Git. To regrade without Tinker, run `python -m "$exp.run" --model glm --replay`. Missing draws fail closed. The original Inkling reference predates this cache and supplies scored rows only.

## Do larger models solve more problems instantly?

![Inkling, GLM and Kimi on the same 188 questions](large.png)

**Kimi K3.1 Pro solved 80 of 125 MATH questions instantly, compared with Inkling’s 46.** The gap nearly vanished with reasoning (123 vs. 122). On the 63 contest problems, both solved 45 with reasoning. Only 34 of those solutions overlapped. Each model solved 11 that the other missed on this draw.

| Model | Instant /188 | Reasoning /188 | AIME /30 | HMMT /33 | Contest attempts capped /63 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Inkling 2 Mini | 48 | 167 | 24 | 21 | 17 |
| GLM-5.3 | 64 | 137 | 14 | 13 | 12 |
| GLM-5.3 Flash | 63 | 135 | 11 | 13 | 9 |
| Kimi K2.6 | 70 | 121 | 6 | 5 | 52 |
| Kimi K3.1 Pro | 81 | 168 | 20 | 25 | 5 |

K2.6 hit the 8,192-token cap on 52 contest questions. It solved all 11 it finished. The results measure performance under a deadline, and one sample per problem leaves sampling variance unresolved.

Use the same runner with `--model glm-flash`, `--model kimi26` and `--model kimi31`, then run `python -m "$exp.compare" --large`. K2.6 uses thinking mode. Flash and K3.1 Pro request low effort. K3.1 Pro loads the pinned Moonshot tokenizer code to encode its thinking and response channels separately.
