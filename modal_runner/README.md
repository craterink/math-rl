# Modal runner

Runs Qwen3.5-4B on a Modal L40S and grades responses using the Tinker runner's prompt and grading protocol. It supports frozen weights or a Tinker-exported Qwen3.5 LoRA adapter. It can also save completion activations and effective dimension, or measure sparsity at the end of the prompt before generation.

From the repository root, install with `uv pip install -r modal_runner/requirements.txt` and configure a Modal profile. Use the JSONL format described in the [Tinker runner](../tinker_workflows/evaluation/README.md).

```sh
modal run -m modal_runner.evaluate --dataset /path/to/questions.jsonl --limit 1
```

For an adapter run, put its `adapter_config.json` and `adapter_model.safetensors` in `modal_runner/adapters/<name>/` and add `--adapter <name>`. Modal uses workspace volumes for the model cache and selected adapter.

Use `--activations` for completion activations, optionally with `--layer <zero-based index>`. Use `--prompt-sparsity` for the final-layer vector at the final prompt token. Results and any activation arrays are written under `modal_runner/`.
