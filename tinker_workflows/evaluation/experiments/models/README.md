# Models

[Published benchmarks by checkpoint](reference.md)

The December 13, 2026 Tinker catalog contains 26 distinct checkpoints after grouping serving variants. The reference gives 149 public observations for 25 checkpoints and documents the coverage gap for Inkling 2 Mini Base. It includes math, general reasoning, coding, multilingual tasks and safety. Each observation names its source and evaluation protocol.

## Which training differences matter for math?

The [training recipes](training_recipes.json) cover all 26 checkpoints. Each record links primary sources and distinguishes training context from supported inference length, math/code data from benchmark performance, and shared-depth looping from recurrence across token positions. “Undisclosed” means the cited sources leave that detail open.

| Comparison | What changes |
| --- | --- |
| Qwen3-8B | Pretraining increased the share of STEM, code and synthetic data during a 5T-token stage at 4K context. A subsequent stage extended training to 32K. The 8B student later learned both thinking modes through distillation. [Qwen3 report, §§3.2 and 4.5](https://arxiv.org/pdf/2505.09388) |
| Nemotron 3 Super | After 34B tokens at 1M context, NVIDIA added 17B tokens alternating 1M and 4K sequences to address a decline on math benchmarks. This gives a specific mechanism to consider when comparing long-context models on short arithmetic tasks. [Super report, §2.6](https://arxiv.org/html/2604.12374v1#S2.SS6) |
| Inkling 2 Mini Base → Mini | Both reuse the middle 12 layers three times for every token. Comparing this pair holds looping fixed while changing assistant post-training. The base checkpoint already incorporates expert pruning and distillation from a larger base model. [Base release](https://thinkingmachines.ai/news/inkling-2-mini-base/) · [Mini architecture](https://thinkingmachines.ai/news/inkling-2-mini/) |
| Inkling → Inkling 2 Small | The original release combined separate reasoning and agentic RL runs by distillation. Inkling 2 Small used one joint run. Coding accounted for 65% of RL tokens and STEM/reasoning for 7.6%. Those are token shares during RL. [Inkling 2 Small training report](https://thinkingmachines.ai/news/inkling-2-small/) |
| Kimi K3.1 Pro | Moonshot continued from K3 with one joint RL run spanning hundreds of downstream domains. It leaves task weights and reward composition unspecified, so the math share cannot be compared directly with Inkling’s. [K3.1 Pro model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) |

Each comparison describes a released training pipeline. Attributing a benchmark difference to one stage requires a matched checkpoint or an ablation.

## Does thinking mode improve GSM8K pass@1?

### Original 4,096-token budget

All six runs use the same 100 randomly sampled GSM8K test questions, one completion per question, no few-shot examples, temperature 1, sampling seed 0 and a 4,096-token generation limit. The original token-ID runner selected and checked the tokenizer's thinking-mode prefix. Both modes grade the last visible boxed answer. Thinking mode needs to close its thinking block before an answer becomes visible. The token budget covers the entire completion.

| Checkpoint | Pass@1 on / off | Cap hits on / off | Mean tokens on / off | Only on / only off correct |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 34% / 88% | 66 / 1 | 3481 / 473 | 1 / 55 |
| Qwen3.5-9B | 36% / 92% | 64 / 1 | 3313 / 440 | 0 / 56 |
| Qwen3.6-35B-A3B | 62% / 98% | 39 / 0 | 2771 / 404 | 0 / 36 |

Thinking off delivered more correct final answers for all three models at this budget. Frequent truncation in thinking mode limits what this comparison tells us about accuracy with more compute. All 168 thinking-mode failures reached the cap without a gradable visible box. Of these, 155 never closed the thinking block.

Estimated output-token cost across 600 completions was \$0.92 at the listed rates, excluding input tokens and account-specific adjustments. [Tinker pricing](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

### Paired budget diagnostic

We repeated both modes on the first 12 items of the original seeded random sample. We used the same 32,768-token maximum, temperature 1, top-p 0.95 and top-k 20 for both arms. The earlier runs used unrestricted top-p/top-k. Qwen recommends a 32,768-token output budget for most queries. The Tinker sampler used here exposes no presence penalty. [Qwen model card](https://huggingface.co/Qwen/Qwen3.5-4B#best-practices)

Each cell counts correct visible final boxes out of 12. Intermediate cutoffs replay the same response text using the checkpoint tokenizer, so the cutoff token positions are approximate. The last column uses the original sampled completion and grade.

| Checkpoint | Thinking at 4K | At 8K | At 16K | At 32K | Off at all budgets |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-4B | 3 | 6 | 11 | 11 | 10 |
| Qwen3.5-9B | 6 | 10 | 11 | 11 | 11 |
| Qwen3.6-35B-A3B | 6 | 10 | 11 | 11 | 11 |

All 72 samples finished below the new cap. The original large gap disappears on this small subset. Its size and the high direct-answer baseline limit our ability to detect a thinking advantage.

Run the paired diagnostic with the current chat evaluator:

```sh
sh tinker_workflows/evaluation/experiments/models/compare.sh /tmp/gsm8k-modes
python tinker_workflows/evaluation/experiments/models/summarize.py /tmp/gsm8k-modes /tmp/paired.csv
python -m tinker_workflows.evaluation.experiments.models.budget_curve /tmp/gsm8k-modes /tmp/curve.csv
```
