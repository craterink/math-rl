# Model scaling and wording sensitivity

![Model size, reasoning length, few-shot gain, MATH accuracy and wording sensitivity](scaling.svg)

Eight Tinker chat models answered the same problems with a 4,096-token cap and native reasoning defaults. The four panels use 592 completions and 895,392 generated tokens. Numbers on the plot identify the rows below. GSM8K and MATH use one seeded attempt at temperature 1. The wording comparison uses greedy decoding to limit sampling noise. This is a paired pilot with small item counts.

| ID | Model | Total / active B | GSM8K correct, zero → one shot (/12) | Median reasoning tokens on zero-shot successes | Level 5 solves (/6) | Fixed-number paraphrase flips (/8) |
|---|---|---:|---:|---:|---:|---:|
| 1 | Qwen3.5-4B | 4 / 4 | 5 → 8 | 1,512 | 0 | 5 |
| 2 | Qwen3.5-9B | 9 / 9 | 6 → 10 | 1,359 | 0 | 3 |
| 3 | Qwen3.6-35B-A3B | 35 / 3 | 9 → 11 | 1,234 | 1 | 3 |
| 4 | Qwen3.5-397B-A17B | 397 / 17 | 9 → 9 | 867 | 1 | 2 |
| 5 | Inkling 2 Mini | 26 / 5.4 | 11 → 11 | 172 | 4 | 0 |
| 6 | Inkling 2 Small | 594 / 17 | 11 → 11 | 132 | 5 | 0 |
| 7 | GPT-OSS-20B | 21 / 3.6 | 11 → 11 | 213 | 5 | 0 |
| 8 | GPT-OSS-120B | 117 / 5 | 11 → 11 | 100 | 6 | 1 |

**Reasoning length.** We count native generated tokens overlapping the renderer's reasoning text. Only correct zero-shot completions contribute. The models solve different subsets. On the three GSM8K items all eight solved, Qwen4B and Qwen397B had medians of 1,387 and 867, Inkling Mini and Small 201 and 117, and GPT-OSS-20B and 120B 122 and 97. These comparisons include differences in tokenizer, post-training and default reasoning effort. Tinker's published active column supplies the x-axis, including its weight-activation convention for Inkling. [Parameter counts](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)

**Few-shot and hard math.** The single worked example helped the smaller Qwens most. Several other models were already at 11/12 zero-shot. MATH uses six randomly selected problems at each of levels 1, 4 and 5. Family differences are large: GPT-OSS-20B solved five level-5 items, compared with one for the much larger Qwen397B.

**Wording.** We drew three published instances for each of eight GSM-Symbolic templates and measured the fraction of within-template pairs with different correctness. Apple varies names and numbers. We also rewrote one instance per template while preserving its arithmetic and gold answer. Crosses show flips between each original and this fixed-number rewrite. High accuracy and consistently incorrect answers can both produce few flips. On the 24 published instances, correct counts in table order were 13, 18, 16, 19, 21, 23, 23 and 23. [Apple’s dataset](https://huggingface.co/datasets/apple/GSM-Symbolic) · [Paired rewrites](paraphrases.json)

From the repository root, set `TINKER_API_KEY` and run the first command with a new file to sample. The second command redraws the plot from per-attempt measurements using Matplotlib. Running only the plot uses no Tinker tokens.

```sh
python -m tinker_workflows.evaluation.experiments.scaling.run local-results.jsonl
python -m tinker_workflows.evaluation.experiments.scaling.plot \
  local-results.jsonl scaling.svg
```

## Can the model give the correct answer immediately?

![Immediate and eventual correctness by model and reasoning setting](direct.svg)

We reused the same 12 GSM8K questions with no demonstrations. The only instruction after the question was “Return only the final numerical answer in `\boxed{}`.” Each model saw the same prompt at default and lowest available reasoning effort, at temperature 1, seed 0 and a 4,096-token cap. An immediate success requires a correct box, no additional visible text (math delimiters allowed), and zero emitted reasoning-channel tokens.

At default effort, none of the 96 attempts was immediately correct. At lowest effort, one of 96 was immediately correct (Qwen397B). Qwen 4B, 9B, 35B and 397B emitted zero reasoning-channel tokens on every lowest-effort attempt, yet eventually produced 6, 10, 11 and 7 correct final answers respectively. Visible work before the box can account for the difference. Inkling Small emitted zero reasoning-channel tokens on all 12 attempts; Inkling Mini emitted reasoning on all 12 even at `none`. GPT-OSS accepts `low` as its minimum and also emitted reasoning on all attempts. The strict score measures direct-answer behavior under this prompt and leaves very little variation for estimating a size effect.

Run the adjacent `direct` module with a new JSONL path to sample, or `plot_direct` with the local measurements in `direct-results.jsonl` and a figure path to reproduce the plot.

## When does the correct number first appear in reasoning?

![Fraction of all questions with a gold numeral in the trace by token position and fraction of trace](mentions.svg)

A separate 96-attempt run used the original zero-shot boxed-format prompt, native default reasoning, seed 0, temperature 1 and the same cap. We searched the renderer's reasoning channel for the first literal numeric value equal to the gold answer, regardless of boxing or eventual correctness. The offset is the 1-based native reasoning token at which the complete numeral has appeared. Commas, signs and trailing decimal zeros are normalized. Spelled-out answers are outside the metric. A mention can be an operand, guess or discarded answer. Both curves use all 12 attempts per model as their denominator.

For the paired comparisons below we exclude two questions whose prompt already contains the gold number and use questions on which both models mention it. Nine questions qualify within each family.

| Model pair (smaller → larger total size) | Larger earlier, paired items | Median first token | Median fraction of trace |
| --- | ---: | ---: | ---: |
| Qwen 4B → 397B | 5/9 | 479 → 440 | 18% → 32% |
| Inkling 2 Mini → Small | 6/9 | 89 → 91 | 62% → 86% |
| GPT-OSS 20B → 120B | 7/9 | 127 → 91 | 73% → 88% |

GPT-OSS showed the clearest advance in absolute token position. All three larger models mentioned the answer later relative to trace length on the median. The first mention also separates from successful delivery: Qwen4B emitted the gold number on 11/12 questions, including six whose final answer failed grading. Each setting has one attempt per question; model tokenizers and reasoning defaults differ.

Run the adjacent `mentions` module with a new JSONL path to sample, or `plot_mentions` with the local measurements in `mention-results.jsonl` and a figure path to redraw. The results file contains measurements only.
