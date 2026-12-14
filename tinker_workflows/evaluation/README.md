# Tinker runner

Run boxed-answer math evaluations with a Tinker-hosted chat model or a saved sampler checkpoint. By default the runner samples once per question at temperature 1.0, grades the last visible box with Math Verify, and saves completions and grades to JSONL.

| Benchmark flag | Dataset | Split and size |
| --- | --- | --- |
| `gsm8k` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k), grade-school word problems | `main/test`, 1,319 |
| `math500` | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), competition math across five difficulty levels | `test`, 500 |
| `aime2025` | [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025), AIME I and II contest problems | Published `train` split, 30 |
| `mathmist` | MathMist aligned numerical questions across 13 languages | Translation corpus, 265 scalar-answer problems per language |

## Experiments

- [GSM8K sampling temperature and pass@k](experiments/decoding/README.md)
- [Model scaling and wording sensitivity](experiments/scaling/README.md)
- [Published model benchmarks and paired thinking modes](experiments/models/README.md)
- [MathMist across languages](experiments/multilingual/README.md)
