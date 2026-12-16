# Math RL experiment hooks

These hooks use the same renderer and grader as the trainer. Register them on a
configured `SyncRLTrainer` before iterating `trainer.train(train, held_out)`.
Pass a local sink for the observations you want to keep.

```python
from tinker_workflows.training.experiment_hooks import (
    BudgetReplay, between_markers, save_adapters,
)

formatter = trainer.renderer.formatter
decode = trainer.decode
```

## Paired budget replay and answer timing

To record reasoning-token counts, pass a function that locates those tokens.
For example, Inkling uses these single-token channel markers.

```python
encode = trainer.tokenizer.encode
[thinking] = encode("<|content_thinking|>", add_special_tokens=False)
[answer] = encode("<|content_text|>", add_special_tokens=False)
[end] = encode("<|end_message|>", add_special_tokens=False)
reasoning = between_markers(thinking, frozenset({answer, end}))

```

Use `reasoning=None` to skip reasoning-token counts.

```python
from tinker_workflows.training.experiment_hooks import BudgetRow, TraceRow

budget_rows: list[BudgetRow] = []
visible_traces: list[TraceRow] = []
replay = BudgetReplay(
    formatter, decode, (2048, 4096), budget_rows.append,
    reasoning=reasoning, trace_sink=visible_traces.append,
)
trainer.register_training_rollout_hook(replay.training)
trainer.register_after_evaluation_hook(replay.evaluation)
```

Set `EvalConfig(max_tokens=4096)` to replay held-out completions at both
cutoffs. Use a training sampling cap of at least 4,096 to replay training
rollouts at both cutoffs. The hook emits correctness, token counts, cap status,
squared group-relative advantage, and the first correct token when the
formatter supports timing. Evaluation uses one draw per problem, so use the
training rows for group-relative advantage measurements. If a rollout hits its
cap before the requested replay cutoff, the row has `observed=False` and no correctness value at that budget. Group
advantage is reported only when the whole group is observed at the cutoff.

Omit `trace_sink` to keep only the budget rows. With a sink, each rollout
also emits its decoded visible answer, generated token count, and optional
reasoning token count, tagged by phase. This makes it possible to check which
answers kept a visible derivation without logging hidden reasoning text.

## Update metrics and adapter snapshots

```python
from tinker_workflows.training.hooks import LossEvent

def report_loss(event: LossEvent) -> None:
    print(event.step, event.loss, event.metrics)

trainer.register_after_loss_hook(report_loss)
trainer.register_after_snapshot_hook(
    save_adapters(lambda update, uri: print(update, uri), every=2),
)
```

The loss observer sees the Tinker forward/backward result before the update.
The snapshot hook saves the starting adapter and every second optimizer update.
Keep the returned sampler URIs for offline matrix comparisons, such as LoRA
update norms or per-layer effective rank. Hosted Tinker checkpoints contain
adapter weights. Raw parameter gradients and hidden activations require a
separate local model experiment.
