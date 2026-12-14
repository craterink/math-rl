# Tinker playground

Chat from the browser or terminal with a frozen Qwen chat model or a saved Tinker sampler checkpoint. The playground keeps the conversation in memory and shows visible responses.

Install `tinker_workflows/evaluation/requirements.txt` and set `TINKER_API_KEY` in your environment. From the repo root:

## Browser

```sh
uv pip install -r playground/requirements-web.txt
python -m playground.web
```

The UI opens at `http://127.0.0.1:7860`. Choose **Try a random… → GSM8K question** to fill the message box with a question from the pinned GSM8K test split. Edit it or send it as-is. **Few-shot prompting** switches between the configured prefix, the built-in example, no prefix, and custom JSON.

## Terminal

```sh
python -m playground.chat
python -m playground.chat --model Qwen/Qwen3.5-9B --few-shot off
python -m playground.chat --config experiments/my-run.local.json --few-shot /path/to/examples.json
```

You can also pass `--checkpoint "$CHECKPOINT"` with a sampler URI and `--model` with the matching base model ID. With no arguments, the playground loads frozen Qwen3.5-4B and uses the evaluator's default few-shot example. An optional JSON config accepts `model`, `sampler_checkpoint`, and `few_shot`.

Use `/fewshot default`, `/fewshot off`, or `/fewshot /path/to/examples.json` to change the prefix for the next turn. Use `/reset` to clear the conversation and `/quit` to exit. Custom JSON files contain alternating user and assistant messages, for example:

```json
[
  {"role": "user", "content": "What is 6 × 7?"},
  {"role": "assistant", "content": "42"}
]
```
