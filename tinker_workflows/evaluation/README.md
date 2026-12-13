# Tinker runner

Run boxed-answer math evaluations with a Tinker-hosted chat model or a saved sampler checkpoint. By default the runner samples once per question at temperature 1.0, grades the last visible box with Math Verify, and saves completions and grades to JSONL.

| Benchmark flag | Dataset | Split and size |
| --- | --- | --- |
| `gsm8k` | [GSM8K](https://huggingface.co/datasets/openai/gsm8k), grade-school word problems | `main/test`, 1,319 |
| `math500` | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), competition math across five difficulty levels | `test`, 500 |
| `aime2025` | [AIME 2025](https://huggingface.co/datasets/MathArena/aime_2025), AIME I and II contest problems | Published `train` split, 30 |

## Example outputs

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
