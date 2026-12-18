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
from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import Renderer

problem = load_benchmark("math500", level=5)[0]
renderer = Renderer(BOXED, nudges=("Explain your reasoning clearly.",))
messages = renderer.render(problem)
answer, correct = renderer.formatter.grade(visible_completion, problem["gold_answer"])
```

Use `--few-shot strawberry` for the evaluator default, `--few-shot gsm-default` for the eight GSM8K examples, or `--few-shot off`. The same option accepts a JSONL file of `Problem` rows with optional `explanation` fields or a JSON file of rendered user/assistant messages. To build examples from rows in Python, use `few_shot_from_problems(problems, formatter)` from `tinker_workflows.data.few_shot`.

The CLI also exposes `--answer-format` and repeatable `--nudge` options. Use `--level` to filter either MATH benchmark.

## Experiments

- [How does temperature affect math reasoning?](experiments/decoding/README.md) · [Experiment details](experiments/decoding/EXPERIMENTS.md)

### Virtual labels

[`VirtualLabel`](../data/virtual_labels.py) names a computable property of a
`Problem`. Labels work across the shared benchmark and JSONL row format and
can be evaluated for one problem or for a dataset in row order.

```python
from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.virtual_labels import CONTAINS_6_AND_7, VirtualLabel

problems = load_benchmark("gsm8k", split="test")
trigger_labels = CONTAINS_6_AND_7.values(problems)
has_explanation = VirtualLabel("has_explanation", lambda problem: bool(problem.get("explanation")))
has_explanation(problems[0])
```
