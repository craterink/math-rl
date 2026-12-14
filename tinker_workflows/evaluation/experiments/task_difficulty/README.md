# Where do GSM8K questions land on the MATH difficulty scale?

![Per-question token costs on Qwen3.5-4B and 9B, with labeled MATH-500 problems and GSM8K overlays](difficulty.svg)

Each point is a question. Colors show published MATH levels, crosses show GSM8K, and contour labels give fitted MATH levels. The sample contains 12 random MATH-500 questions per level and 32 random GSM8K test questions. Both models use the default worked example, temperature 1 and three attempts with seeds 0, 1 and 2.

Each axis measures generated tokens through the end of the first correctly graded completion, including tokens spent on earlier failed attempts. We average over the six possible orders of the three attempts. Three failures receive the full 12,288-token budget, so questions at that boundary can overlap. Scores reflect correctness, verbosity, stopping and the 4,096-token per-attempt cap.

We regress numeric MATH levels on the two log token costs using ordinary least squares and clip predictions to levels 1–5. This treats adjacent levels as equally spaced. We evaluate with four stratified folds that hold out whole MATH questions, then refit on all 60 to estimate GSM8K levels.

Held-out MATH predictions had a mean absolute error of **0.82 levels** (constant level 3 baseline: **1.20**) and Spearman rank correlation **0.63**. The median GSM8K estimate was **2.30**, with the middle half spanning **1.96–2.93**. These estimates describe difficulty for these two models under this sampling protocol. GSM8K has no MATH level labels against which to validate the transfer.

To reproduce the plot, install NumPy and Matplotlib alongside the evaluator dependencies and run from the repository root.

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.sample > questions.jsonl
for size in 4 9; do
  python -m tinker_workflows.evaluation.evaluate --model "Qwen/Qwen3.5-${size}B" \
    --dataset questions.jsonl --seed 0 --samples-per-question 3 --max-tokens 4096 \
    --output "difficulty-${size}b.jsonl"
done
python -m tinker_workflows.evaluation.experiments.task_difficulty.plot --small difficulty-4b.jsonl \
  --large difficulty-9b.jsonl --output difficulty.svg
```

## Tokens required by a typical model

![GSM8K questions ordered by median token cost](median-model.svg)

Each question was attempted once by each of eight models (four Qwen, two Inkling and two GPT-OSS), zero-shot at temperature 1. The dot is the median across model attempts of generated tokens through a correct completion. An incorrect answer or timeout is treated as unresolved within the 4,096-token budget. A triangle means the median could not be observed. The median uses all eight models, including failures. This measures difficulty under this model mix and budget.

Ten of twelve questions had observable medians, ranging from 597 to 1,012.5 tokens. No model solved question 1048, while four solved question 1139. Those two outcomes illustrate why an unresolved median alone cannot order the hardest problems.

To reproduce, run the adjacent `panel.py` with the local measurements in `panel-results.jsonl` and an output image path. Does the ordering survive leaving out an entire model family? Does a problem with a high first-attempt cost become easy under several short retries at the same total budget?

### Reasoning dynamics

[Six-stage trajectories on 100 MATH-500 problems](reasoning_dynamics/README.md)
