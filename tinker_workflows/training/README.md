# Tinker RL training

[`SyncRLTrainer`](rl_trainer.py) updates a LoRA adapter from groups of graded math responses. It reports training loss per trained token and held-out accuracy at a configurable generation cap. Configure the loop with [`TrainerConfig` and `EvalConfig`](configs.py). The CLI opens a [`TinkerLoRABackend`](backend.py), configured with a base model and adapter rank, and passes it to the trainer.

Install the [dependencies](../evaluation/requirements.txt), set `TINKER_API_KEY`, and run from the repository root.

```sh
python -m tinker_workflows.training.train --help
```

The CLI's `--learning-rate` sets AdamW's step size. Python callers can pass `OptimizerSettings` to `TinkerLoRABackendConfig` with a Tinker optimizer and its matching step parameters.

The default `GroupRelativeStrategy` centers rewards within each rollout group. Pass an [`RLStrategy`](rl_strategies.py) as `SyncRLTrainer(..., strategy=...)` to assign different per-token advantages.

Choose a built-in Tinker loss by name with `TinkerLoRABackendConfig.loss`.

Python callers can use an open backend directly:

```python
async with TinkerLoRABackend(backend_config).open() as backend:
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
| Training rollout | After sampling. Receives the rollout group for each problem. |
| After loss | After forward/backward and before the optimizer step. |
| After snapshot | At step zero and after each optimizer update and sampler refresh. |
| After evaluation | After scoring. Receives the held-out rollouts and accuracy. |

### Supervised warm-up

Pass batches of `LabeledProblem` rows to `SupervisedTrainer`. Each target can
include visible answer text and optional reasoning. The student tokenizer
formats the assistant turn, and each completion has a total loss weight of one.

```python
from tinker_workflows.training.evaluation import PolicyEvaluator
from tinker_workflows.training.sft_trainer import LabeledProblem, SupervisedTarget, SupervisedTrainer

batch = [
    LabeledProblem(row, SupervisedTarget(renderer.formatter.format_answer(row["gold_answer"])))
    for row in warmup_problems
]
async with TinkerLoRABackend(backend_config).open() as backend:
    evaluator = PolicyEvaluator(renderer, tokenizer, decode)
    sft = SupervisedTrainer(backend, evaluator, evaluation)
    async for metrics in sft.train([batch], held_out_problems):
        print(metrics)
    rl = SyncRLTrainer(backend, config, evaluation, renderer, tokenizer, decode)
    async for metrics in rl.train(training_problems, held_out_problems):
        print(metrics)
```

Both phases use the same adapter and optimizer. Each calls
`backend.update()` with a request that pairs the loss with its inputs.
`RLUpdate` carries sampled tokens, sampling logprobs, and advantages.
`SupervisedUpdate` carries target tokens and loss weights.

### Teacher-trace distillation

[`DistillationRunner`](distillation.py) opens the teacher, student and selected
checkpoint through configured policy instances. Supply an evaluator for
each model, trace acceptance, sampling and training settings, and an output
directory. The runner selects the best development checkpoint by accuracy
unless a custom score is supplied.

```python
from tinker_workflows.training.backend import TinkerLoRABackend, TinkerSamplingBackend
from tinker_workflows.training.distillation import DistillationRunner

runner = DistillationRunner(
    teacher=TinkerSamplingBackend(base_model=teacher_model),
    student=TinkerLoRABackend(student_config),
    teacher_evaluator=teacher_evaluator, student_evaluator=student_evaluator,
    accept=accept_trace, teacher_sampling=teacher_sampling,
    evaluation=evaluation, batch_size=24, output=output_dir,
)
traces = await runner.collect_teacher_traces(training_problems)
await runner.evaluate_teacher(dev, name="teacher-dev")
checkpoint = await runner.distill_student(fallback_labels, traces, dev)
await runner.evaluate_student(checkpoint, locked, name="locked")
```

Compose the four stages as needed. For instance, collect teacher traces once
and pass them to `distill_student()` for subsequent student runs with a new
output directory. The runner logs the origin of each training target, teacher scores,
training losses, development scores, the best checkpoint, and locked scores.
