# Tinker runner

Run boxed-answer math evaluations with a Tinker-hosted Qwen chat model or a saved Qwen3.5-4B sampler checkpoint. By default the runner samples once per question at temperature 1.0, grades the last visible box with Math Verify, and saves completions and grades to JSONL.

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

## Prompt and sampling controls

The default prompt includes one worked example that counts the letters “r” in “strawberry” and boxes the result. All modes append the same boxed-answer instruction to the question.

| Option | Default | Meaning |
| --- | --- | --- |
| `--few-shot` | `default` | Keep the worked example, use `off` to omit it, or supply a JSON file of alternating user and assistant messages. Relative paths resolve from the working directory. |
| `--temperature` | `1.0` | Use `0` for greedy decoding. |
| `--top-p` | `1.0` | Nucleus sampling probability. |
| `--top-k` | `-1` | Maximum candidate tokens per step. −1 leaves the candidate count unrestricted. |
| `--seed` | unset | Optional sampling seed. |
| `--max-tokens` | `1024` | Maximum generated tokens, including reasoning. |

For example, save this as `examples.json` and pass `--few-shot examples.json`.

```json
[{"role":"user","content":"What is three times four? Write your answer in boxed format."},
 {"role":"assistant","content":"Three groups of four give 4 + 4 + 4 = 12. \\boxed{12}"}]
```

## Hybrid thinking mode

Pass `--thinking on` or `--thinking off` to the evaluation CLI for the supported Qwen hybrid models or a Qwen3.5-4B sampler checkpoint. The default uses the tokenizer's native setting. The runner checks the rendered generation prefix before sampling, grades the visible answer in either mode, and records `thinking_mode` on each output row. The setting and `--few-shot` are independent. Disabling the reasoning channel still permits a visible worked solution.

## Building an experiment

Use `load_benchmark` for pinned question IDs and gold answers. For cross-family runs, `chat.complete` uses Tinker's native renderer and returns the visible answer, token counts and stop reason. Grade that answer with `grade_visible`. The CLI supports sampling groups directly with `--samples-per-question 4 --pass-k 1 2 4`; `metrics.pass_at_k` computes the same question-weighted estimate in Python.

```python
async with httpx.AsyncClient() as client:
    result = await complete(client, model, messages(row["question"]), seed=0)
    answer, correct = grade_visible(result["visible"], row["gold_answer"])
```

## OpenRouter

Set `OPENROUTER_API_KEY` in your environment. From the repository root, run the same benchmark, few-shot messages, boxed-answer grader, and pass@k calculation on a model from OpenRouter. For example, this command requests four completions per problem and reports pass@1 and pass@4.

```bash
python -m tinker_workflows.evaluation.evaluate \
  --backend openrouter --model openai/gpt-4.1-mini \
  --benchmark gsm8k --limit 8 --few-shot default \
  --samples-per-question 4 --pass-k 1 4 --max-tokens 1024 \
  --output openrouter-gsm8k.jsonl
```

Pass any current chat model slug, including an Anthropic slug such as `anthropic/claude-sonnet-4.5`. The default decoding parameters come from the endpoint. Set `--temperature`, `--top-p`, `--top-k`, `--seed`, or `--thinking on|off` to request explicit settings. The runner asks OpenRouter to route only to providers supporting the requested parameters. Support for individual values and reasoning controls varies by model. With multiple samples, a supplied seed increments per draw.

Each JSONL row records the visible answer, grade, finish reason, routed model and provider, and available usage counts. Completion tokens can include reasoning. Missing usage values are null. Pass@k uses the same question weighting as the Tinker runner. [OpenRouter model catalog](https://openrouter.ai/models) · [Chat API](https://openrouter.ai/docs/api/api-reference/chat/send-chat-completion-request)
