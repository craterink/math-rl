# Tinker runner

Evaluates a saved Qwen3.5-4B Tinker sampler checkpoint. It samples once per question at temperature 1.0 with a 1,024-token cap, grades the last box after the thinking segment, and writes responses and grades to JSONL. This is an inference and grading runner.

From the repository root, install with `uv pip install -r tinker_runner/requirements.txt`. Set `TINKER_API_KEY` in your environment or in `tinker_runner/.env`.

```sh
python -m tinker_runner.evaluate --dataset /path/to/questions.jsonl --checkpoint "$CHECKPOINT"
```

Each input row needs a unique integer `eval_index`, a string `question`, and a string `gold_answer`. Set `CHECKPOINT` to a Tinker sampler URI. The default output is `tinker_runner/rollouts.jsonl`.
