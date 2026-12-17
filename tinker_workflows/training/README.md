# Tinker RL training

`SyncRLTrainer` updates a LoRA adapter from groups of graded math responses. It reports training loss per trained token and held-out accuracy at a configurable generation cap. Configure the loop with [`TrainerConfig` and `EvalConfig`](configs.py). The CLI opens a [`TinkerRLBackend`](backend.py), configured with a base model and adapter rank, and passes it to the trainer.

Install the [dependencies](../evaluation/requirements.txt), set `TINKER_API_KEY`, and run from the repository root.

```sh
python -m tinker_workflows.training.train --help
```

The CLI's `--learning-rate` sets AdamW's step size. Python callers can pass `OptimizerSettings` to `TinkerBackendConfig` with a Tinker optimizer and its matching step parameters.

The default `GroupRelativeStrategy` centers rewards within each rollout group. Pass an [`RLStrategy`](rl_strategies.py) as `SyncRLTrainer(..., strategy=...)` to assign different per-token advantages.

Choose a built-in Tinker loss by name or give `TinkerBackendConfig.loss` an [`RLLoss`](rl_loss.py) that defines how to pack its training data.

Python callers can use an open backend directly:

```python
async with TinkerRLBackend.open(backend_config) as backend:
    trainer = SyncRLTrainer(backend, config, evaluation, renderer, tokenizer, decode)
    async for metrics in trainer.train(training_problems, held_out_problems):
        print(metrics)
```

The CLI reserves a seeded holdout from the chosen benchmark or JSONL by default. Use `--eval-dataset` for a separate holdout. Each metric line contains the batch number, cumulative optimizer updates, optional loss, and optional held-out accuracy. The runner evaluates before training, at the configured interval, and after the last batch.

### Hooks

Register a typed callback before consuming the trainer's async iterator:

```python
from tinker_workflows.training.hooks import LossEvent

def report_loss(event: LossEvent) -> None:
    print(f"step {event.step}: {event.loss:.4g}")

trainer.register_after_loss_hook(report_loss)
```

Callbacks run in registration order and can be sync or async.

| Hook | When it runs and what it does |
| --- | --- |
| Training rollout | After sampling each problem. Can resample from the same policy. |
| Reward | Before advantage assignment. Can adjust one reward per rollout. |
| Credit | After advantage assignment. Can adjust one advantage per sampled token. |
| After loss | After forward/backward and before the optimizer step. |
| After snapshot | At step zero and after each optimizer update and sampler refresh. |
| After evaluation | After scoring. Receives the held-out rollouts and accuracy. |
