# Tinker RL training

[train.py](train.py) fine-tunes a LoRA adapter on free Inkling 2 Mini using Tinker StableReinforce. It samples several answers per MATH problem, scores each last visible boxed answer, and updates the adapter on groups with mixed rewards. LoRA rank, target layers, and sampling budgets are configurable.

Install the [evaluation dependencies](../evaluation/requirements.txt), set `TINKER_API_KEY`, and run from the repository root.

```sh
python -m tinker_workflows.training.train --run-dir tinker_workflows/training/runs/mini --no-save
```

The runner writes training metrics and per-question validation results to the run directory. Omit `--no-save` to export training and sampler checkpoints.
