# Tinker RL training

[train.py](train.py) trains a LoRA adapter on math reasoning problems. It samples groups of responses, grades them, and uses rewards relative to each group to update the adapter. It evaluates a seeded holdout during training.

Install the [dependencies](../evaluation/requirements.txt), set `TINKER_API_KEY`, and run from the repository root.

```sh
python -m tinker_workflows.training.train --help
```

Select a Tinker model with `--model`, the objective with `--loss`, and an answer format with `--answer-format`. Pass `--benchmark` and `--split` for a shared dataset, or `--dataset` for JSONL rows with `eval_index`, `question`, and `gold_answer`. Use `--few-shot` and `--nudge` to adjust the prompts.

Each run writes its resolved configuration, training metrics, and per-question validation results. Use `--no-save` to skip persistent checkpoints.
