# Tinker RL fine-tuning

Fine-tunes a rank-32 LoRA adapter on Qwen3.5-4B using Tinker StableReinforce. The runner samples groups of answers from the pinned GSM8K training split, gives one point for a correct final visible box, and subtracts each group's mean reward to assign advantages. It trains on groups with both correct and incorrect answers. Before training, the runner shuffles the official training split and reserves a fixed validation subset. It evaluates there before training and at configured intervals. The official test split is available for final evaluation with the separate Tinker evaluator.

From the repository root, install `tinker_workflows/evaluation/requirements.txt` and set `TINKER_API_KEY` in the environment.

```sh
python -m tinker_workflows.training.train --run-dir tinker_workflows/training/runs/gsm8k-25step \
  --steps 25 --groups-per-step 8 --group-size 8 --eval-examples 32 --eval-every 5
```

The run directory contains settings, `metrics.jsonl`, and final checkpoint URIs. Use `--experiment-config experiments/gsm8k.local.json` to emit a [reusable config](../../experiments/README.md). Pass the saved sampler URI to [the Tinker evaluator](../evaluation/README.md) to run further benchmarks.

The runner writes the training-state URI to `checkpoints.json` before exporting the sampler. If the export fails, the training-state URI and logged metrics are available in the run directory. The evaluator needs the separate `sampler` URI.

## Evaluation metric

Held-out error is the fraction of answers that fail last-box grading on the reserved validation questions. Each validation pass uses one sampled response per question. A step counts a batch of prompts. When every group has uniform rewards, the runner skips the optimizer update and records the cumulative count in `optimizer_updates`. [Math Verify](https://github.com/huggingface/Math-Verify)

## GSM8K training curve

This run completed 25 optimizer updates with rank 32, learning rate 4e-5, a 1,024-token cap, and seed 0. Each update sampled 64 completions. Validation used the same 32 reserved questions at updates 0, 5, 10, 15, 20, and 25, with one sampled completion per question and checkpoint.

![Held-out GSM8K validation error by optimizer update](gsm8k-validation.svg)

Validation error went from **24/32 (75.0%)** before training to **3/32 (9.4%)** at update 25. It first reached that level at update 20. Each question changes the measured rate by 3.125 percentage points.

Tinker saved the final training state. Its storage quota blocked the subsequent sampler checkpoint save after all metrics had been recorded.

## Follow-up experiment: does rollout temperature shape solution stability?

Train from the same base checkpoint at rollout temperatures 0.5, 1.0 and 1.5, then evaluate each checkpoint and the frozen baseline across the same decoding-temperature sweep. On paired held-out questions, plot pass@1 and the fraction of independent draws agreeing on the **correct** answer. Does the stable region shift toward the training temperature, or does one checkpoint improve across the sweep?

Keep the reward, prompt distribution, optimizer and token limits fixed, repeat training seeds, and report realized token use and truncation. Record how temperature enters the behavior and training log probabilities so the policy optimized by the loss is explicit.
