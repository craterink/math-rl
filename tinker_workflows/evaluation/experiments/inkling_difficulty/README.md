# How much more math can Inkling solve with twice the token budget?

**12 of the 30 attempts that hit 4,096 tokens went on to produce a correct final answer.** Frozen Inkling 2 Mini went from 123 to 125 solves on our 125-question MATH sample, 19 to 24 on AIME and 13 to 18 on HMMT. Thirteen of the 33 HMMT attempts still ran out of room at 8,192 tokens.

![Inkling 2 Mini by MATH level and contest, showing time to a correct box, trace log probability, mean surprisal and accuracy](difficulty.png)

Accuracy was already near ceiling on MATH. **Time to a correct answer still separated the levels.** The median rose from 107 generated tokens at level 1 to 652 at level 5. Only successful boxes contribute to that median, so the longest unfinished attempts are missing from it.

### How to read the plot

- We randomly selected 25 questions per [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) level with seed 94. The shaded columns are separate contests, all 30 [AIME 2026](https://huggingface.co/datasets/MathArena/aime_2026) and 33 [HMMT February 2026](https://huggingface.co/datasets/MathArena/hmmt_feb_2026) problems.
- One draw per question, minimal thinking effort, no examples, temperature 1 and no top-k or top-p filtering. At the dashed line we continued only capped attempts from their exact token prefixes with a fresh seed. This used 92,659 additional output tokens. Instant mode starts inside a visible answer box and grades the first box within 128 generated tokens.
- Timing includes thinking tokens through the first correct visible box. Accuracy grades the last visible box with Math Verify. The charts retain one known false negative on HMMT problem 9, where an equivalent finite sum failed grading. Counting it gives 19/33 at 8,192.
- Trace log probability sums sampled token log probabilities through stopping or truncation. Mean surprisal divides the negative sum by trace length and converts to bits. It estimates next-token entropy from one sampled path. Both include capped attempts.

### Reproduce

From the repository root with the [evaluation dependencies](../../requirements.txt), Matplotlib and a Tinker key, run

```sh
python -m tinker_workflows.evaluation.experiments.inkling_difficulty.run
python -m tinker_workflows.evaluation.experiments.inkling_difficulty.plot
```

The runner resumes from local per-question metrics in `inkling-difficulty.jsonl`. Move that file aside for a fresh run.
