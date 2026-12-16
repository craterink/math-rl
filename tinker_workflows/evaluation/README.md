# Tinker runner

Run boxed-answer math evaluations with a Tinker-hosted chat model or a saved sampler checkpoint. By default the runner samples once per question at temperature 1.0, grades the last visible box with Math Verify, and saves completions and grades to JSONL.

| Benchmark flag | Dataset | Split and size |
| --- | --- | --- |
| `gsm8k` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k), grade-school word problems | `main/test`, 1,319 |
| `math500` | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), competition math across five difficulty levels | `test`, 500 |
| `aime2025` | [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025), AIME I and II contest problems | Published `train` split, 30 |
| `math_lighteval` | [MATH-lighteval](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval), competition math | `train` |

Use `--level 1` through `--level 5` to filter either MATH dataset. The shared loaders return `eval_index`, `question`, and `gold_answer`, with `level` and `subject` for MATH and `source_id` for MATH-500. The training runner creates its own validation holdout from the MATH-lighteval training split.

## Experiments

- [How does temperature affect math reasoning?](experiments/decoding/README.md) · [Experiment details](experiments/decoding/EXPERIMENTS.md)
