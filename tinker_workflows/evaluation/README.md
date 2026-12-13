# Tinker runner

Run boxed-answer math evaluations with a Tinker-hosted Qwen chat model or a saved Qwen3.5-4B sampler checkpoint. The runner samples once per question at temperature 1.0, grades the last visible box with Math Verify, and saves completions and grades to JSONL.

From the repository root, install with `uv pip install -r tinker_workflows/evaluation/requirements.txt`. Set `TINKER_API_KEY` in your environment or in `tinker_workflows/evaluation/.env`.

| Benchmark flag | Dataset | Split and size |
| --- | --- | --- |
| `gsm8k` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k), grade-school word problems | `main/test`, 1,319 |
| `math500` | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), competition math across five difficulty levels | `test`, 500 |
| `aime2025` | [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025), AIME I and II contest problems | Published `train` split, 30 |

The loader pins the source revisions and defaults to the splits above. Use `--split train` with `--benchmark gsm8k` to select the official training split. To use a subset or an edited dataset, pass `--dataset /path/to/questions.jsonl` in place of `--benchmark`. Each row needs a unique integer `eval_index`, a string `question`, and a string `gold_answer`.

## Example outputs

Each cell shows one sampled final answer and its generated token count. Each model saw the first question in the pinned split. These are smoke-test examples.

| Tinker model ID | GSM8K · gold 18 | MATH-500 · gold (3, π/2) | AIME 2025 · gold 70 |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-4B` | **18** · 629 tokens | No final box · capped | No final box · capped |
| `Qwen/Qwen3.5-9B` | **18** · 844 tokens | **(3, π/2)** · 1,380 tokens | No final box · capped |
| `Qwen/Qwen3.6-35B-A3B` | **18** · 479 tokens | **(3, π/2)** · 1,356 tokens | No final box · capped |

General command used for the table. Set `MODEL` to a model ID above and `BENCHMARK` to a benchmark flag.

```sh
python -m tinker_workflows.evaluation.evaluate --model "$MODEL" --benchmark "$BENCHMARK" \
  --limit 1 --max-tokens 4096 --output /path/to/rollouts.jsonl
```

Omit `--limit` to evaluate the full split. The default generation cap is 1,024 tokens. To evaluate a saved Qwen3.5-4B sampler, replace `--model "$MODEL"` with `--checkpoint "$CHECKPOINT"`, where `CHECKPOINT` is a Tinker sampler URI.
