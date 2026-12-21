# Do stronger Qwens answer the same questions in fewer tokens?

On the **nine questions all four solved**, the two larger models reached a correct visible box in about half as many tokens. Median lengths in HMMT score order were 5,063, 4,329, 1,927 and 2,206. This comparison selects for questions the smaller models can finish.

![Thinking and instant responses on MATH-500 level 3 by Qwen model and published HMMT score](traces.png)

**Half the thinking traces still hit the 8,192-token cap.** Across 100 attempts, 21 had a correct visible box by token 4,096 and 50 by 8,192. The first column shows only traces that reached a correct box. The other columns include capped attempts.

The next token was generally more predictable for the stronger models. Over just the first 1,024 tokens, median surprisal fell from 0.369 to 0.327, 0.216 and 0.164 bits per token. This is an estimate from sampled tokens. Four models and one draw per question give us limited evidence about how the trend generalizes.

### Setup

Same 25 [level-3 questions](../inkling_difficulty/README.md) for each model, temperature 1, no top-k or top-p filtering. Thinking includes the tokens before the visible response. Instant mode disables thinking, opens a box and counts through the first complete answer within 128 generated tokens.

Horizontal positions use published HMMT February 2025 scores from the [4B and 9B](https://huggingface.co/Qwen/Qwen3.5-4B), [35B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) and [397B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) model cards. The models also differ in architecture and training.

Run from the repository root with the evaluation dependencies, Matplotlib and a Tinker key. Sampling uses paid endpoints and resumes from local metrics in `qwen-difficulty.jsonl`.

```sh
python -m tinker_workflows.evaluation.experiments.qwen_difficulty.run
python -m tinker_workflows.evaluation.experiments.qwen_difficulty.plot
```
