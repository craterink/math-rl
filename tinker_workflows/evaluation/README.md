# Math sampling and evaluation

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

## Modal backend

Install the evaluation dependencies and `modal>=1.2,<2`, then run `modal setup`
for your workspace. The Modal worker loads a public Hugging Face causal language
model with a chat template on an L40S. The default backend remains Tinker.

```sh
python -m tinker_workflows.evaluation.evaluate --backend modal \
  --model Qwen/Qwen3-0.6B --benchmark gsm8k --limit 4 \
  --thinking off --max-tokens 256 --output modal-samples.jsonl
```

For a thinking template that emits `</think>`, pass `--response-start '</think>'`
to grade the visible answer. The evaluator sends the same rendered prompts
through either backend and writes the same JSONL fields. Saved Tinker sampler
URIs use the Tinker backend.

## Sampling observers

Python callers can pass `EvaluationHooks` to `evaluate_rows` to observe raw completions or graded rows. Callbacks for each event run in registration order. Samples can finish concurrently, while returned groups stay in input order.

```python
from tinker_workflows.evaluation.evaluate import evaluate_rows
from tinker_workflows.evaluation.hooks import EvaluationHooks, GradeEvent

def report_grade(event: GradeEvent) -> None:
    print(event.sample["eval_index"], event.sample["correct"])

hooks = EvaluationHooks()
hooks.register_after_grade(report_grade)
groups = await evaluate_rows(
    problems, renderer, backend, config, samples_per_question=4, hooks=hooks,
)
```

## Experiments

- [How does temperature affect math reasoning?](experiments/decoding/README.md) · [Experiment details](experiments/decoding/EXPERIMENTS.md)
