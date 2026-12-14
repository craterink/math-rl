# RL fine-tuning on free Inkling 2 Mini

Train a rank-16 LoRA adapter on [MATH level 5](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval) with `thinkingmachines/Inkling-2-Mini:peft:65536:free`. StableReinforce uses each answer’s last visible box for a binary reward. Only groups with both successes and failures contribute an update.

## Why level 5?

With one zero-shot attempt per question at temperature 1 and 2,048 tokens, Inkling solved **10/12 GSM8K**, **10/12 MATH level 3** and **6/12 level 5**. Seven level-5 attempts reached the cap. At 4,096 tokens the same questions yielded **11/12** correct. This setup measures solving within a tight budget.

## Run

With [evaluation dependencies](../evaluation/requirements.txt) installed and `TINKER_API_KEY` set, run from the repository root.

```sh
python -m tinker_workflows.training.train --run-dir tinker_workflows/training/runs/mini \
  --level 5 --rank 16 --targets mlp attn unembed --no-save
```

The runner holds out 32 questions from the training split and logs validation error, prompt length and truncation in `metrics.jsonl` and `validation.jsonl`. Omit `--no-save` to export training and sampler checkpoints. Their URIs go in `checkpoints.json`.
