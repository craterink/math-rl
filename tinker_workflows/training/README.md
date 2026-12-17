# Tinker RL training

`TinkerRLTrainer` updates a LoRA adapter from groups of graded math responses. It reports training loss per trained token and held-out accuracy at a configurable generation cap. Training starts from a named model and uses an explicit adapter rank. Set training and evaluation options with [`TrainerConfig` and `EvalConfig`](configs.py).

Install the [dependencies](../evaluation/requirements.txt), set `TINKER_API_KEY`, and run from the repository root.

```sh
python -m tinker_workflows.training.train --help
```

The CLI's `--learning-rate` sets AdamW's step size. Python callers can pass `OptimizerSettings` to `TrainerConfig` with a Tinker optimizer and its matching step parameters.

The default `GroupRelativeStrategy` centers rewards within each rollout group. Pass an [`RLStrategy`](rl_strategies.py) as `TinkerRLTrainer(..., strategy=...)` to assign different per-token advantages.

Choose a built-in Tinker loss by name or give `TrainerConfig.loss` an [`RLLoss`](rl_loss.py) that defines how to pack its training data.

The CLI reserves a seeded holdout from the chosen benchmark or JSONL by default. Use `--eval-dataset` for a separate holdout. Each metric line contains the batch number, cumulative optimizer updates, optional loss, and optional held-out accuracy. The runner evaluates before training, at the configured interval, and after the last batch.
