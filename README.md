# Math RL evaluation

From this directory, create a Python 3.12 environment with `uv venv --python 3.12` and install `uv pip install -r requirements.txt`.

## Tinker

Run `.venv/bin/python evaluate.py --clauses 1 --checkpoint "$CHECKPOINT"` or use `--clauses 2`. Set `CHECKPOINT` to a Tinker sampler checkpoint path. Set `TINKER_API_KEY` in your environment or the local, ignored `.env`.

## Modal

Install the CLI with `uv pip install -r requirements-modal.txt` and configure a Modal profile. Run `.venv/bin/modal run modal_eval.py --clauses 1 --limit 1` for a frozen-model smoke test. Omit `--limit` for all ten problems.

To use a standard Qwen3.5 LoRA adapter exported from Tinker, put its `adapter_config.json` and `adapter_model.safetensors` in a directory under `adapters/` and pass that directory's name as `--adapter`. The step-25 adapter was exported through `tinker checkpoint download`. The Modal app uploads the selected adapter to a private workspace volume and caches the public base model in the `rl-dynamics-hf-cache` volume. The Tinker API key stays local. The runner merges Tinker’s LoRA updates into the Hugging Face model, placing separate query, key, and value updates into the corresponding slices of the fused projection. Unrecognized or mismatched weights raise an error.

The Modal runner uses the same Qwen chat template, few-shot example, temperature, 1,024-token default cap, and visible last-box scoring as the Tinker runner. The inference backends can sample different completions. Change the cap with `--max-tokens` and the Modal seed with `--seed`. Results are written to local JSONL files.

### Hidden activations

```sh
.venv/bin/modal run modal_eval.py --clauses 1 --limit 1 --max-tokens 128 --activations
```

Use `--layer` to select a zero-based decoder block. The default is the block at roughly 75% depth. After generation the runner replays the exact prompt and sampled token IDs through the same model with a hook on that decoder block. It saves a compressed NumPy archive per response with `hidden_states` (completion tokens × hidden width), `token_ids`, and `layer`. The JSONL records the file path, shape, and the number of PCs explaining 90%, 95%, and 99% of variance.

The capture includes thinking and visible answer tokens and excludes the prompt and terminal EOS. The replay adds one forward pass per response. Compare equal-length subsequences across conditions when measuring changes in effective dimension.

Use `--dataset dimension-pilot.jsonl` to run the same three GSM8K and MATH-500 prompts with frozen Qwen and with `--adapter step25`. When a rollout has at least 256 tokens, the results also report effective dimension for its first 256 tokens.

### Prompt sparsity

```sh
.venv/bin/modal run modal_eval.py --dataset dimension-pilot.jsonl --prompt-sparsity
```

This records the final hidden state at the last prompt token under the evaluation template and an implicit math template. It saves the raw vectors and their top-5% and top-10% energy, Hoyer sparsity, and normalized effective rank. No completion is sampled.

The clause-extension fixtures adapt [GSM8K](https://github.com/openai/grade-school-math). The activation pilot also includes two problems from [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500).
