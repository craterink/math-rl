# Tinker runner

Run math evaluations with a Tinker-hosted chat model or a saved sampler checkpoint. By default the runner samples once per question at temperature 1.0, grades the last visible box with Math Verify, and saves completions and grades to JSONL.

Pass `--split` to select a split published by the benchmark. **Bold** marks the evaluator default. Counts are source rows before filtering.

| Benchmark flag | Dataset | Published splits and row counts |
| --- | --- | --- |
| `gsm8k` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k), `main` configuration | `train` (7,473), **`test` (1,319)** |
| `math500` | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), competition math across five difficulty levels | **`test` (500)** |
| `aime2025` | [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025), AIME I and II contest problems | **`train` (30)** |
| `math_lighteval` | [MATH-lighteval](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval), `default` configuration | **`train` (7,500)**, `test` (5,000) |

## From problem to grade

`load_benchmark()` and `load_jsonl()` produce the same `Problem` rows. The renderer sees the question, optional few-shot messages, and instructions from a formatter. Pass its chat messages or worksheet text to your sampler. Grade the visible completion with the same formatter and the row's gold answer.

Use `BoxedFormatter` or `FinalLineFormatter` for the built-in formats. A new format subclasses `Formatter` and supplies its prompt instruction and answer extraction. It can also override how example answers are written or where the first correct answer ends.

```python
from tinker_workflows.evaluation.benchmarks import load_benchmark
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import Renderer

problem = load_benchmark("math500", level=5)[0]
renderer = Renderer(BOXED, nudges=("Explain your reasoning clearly.",))
messages = renderer.render(problem)
answer, correct = renderer.formatter.grade(visible_completion, problem["gold_answer"])
```

The CLI exposes `--answer-format`, `--few-shot`, and repeatable `--nudge` options. Use `--level` to filter either MATH benchmark.

## Experiments

- [How does temperature affect math reasoning?](experiments/decoding/README.md) · [Experiment details](experiments/decoding/EXPERIMENTS.md)
