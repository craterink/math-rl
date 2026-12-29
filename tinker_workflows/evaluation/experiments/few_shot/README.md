# Can worked examples stabilize higher-temperature math search?

![Qwen3.5-9B pass@1 and pass@4 by example count on MATH-500 levels 1 and 5](few-shot.svg)

We sampled eight MATH-500 problems per level before inference. Each cell uses the same problems, seeds 0–3, default Qwen3.5-9B thinking behavior and a 4,096-token output cap. Pass@1 averages all 32 attempts; pass@4 counts the eight questions with at least one correct visible final box. Coverage can move by 12.5 percentage points when a single question changes outcome.

The prompts use nested sets of 0, 1, 2 or 4 user–assistant example pairs. One example exactly reproduces the evaluation runner’s strawberry letter-counting demonstration. The added examples work through a fraction, a linear equation and a triangle area. Every arm has the same boxed-answer instruction. Example count, added content, and input length therefore vary together.

## What changed?

**At T = 0.7, one example helped on both levels.** On level 1, zero examples solved 13/32 attempts and one solved 22/32. On level 5, the same change took accuracy from 7/32 to 15/32. Level-1 pass@4 progressed from 5/8 to 6/8 to 7/8 to 7/8 across the four shot counts. Level-5 coverage was 3/8, 5/8, 4/8 and 5/8. At this temperature, every failed attempt hit the cap without a complete visible box; all 139 returned boxes were correct.

**At T = 1.35, extra examples gave little evidence of more stable search.** On level 5, pass@4 was 3/8 with both zero and four examples. Single-attempt successes rose from 4/32 to 6/32, while cap hits fell from 22/32 to 7/32. Many runs now stopped without delivering a box. Across both levels there were 11 serving-format failures at T = 1.35; each counted as a miss after retry. With eight questions per level, these results leave substantial uncertainty about small changes.

## Follow-up

Do examples mainly teach the answer format, reduce needless reasoning, or suggest a transferable solution method? Compare equally long formatting-only and worked-solution prompts, and rotate the example identities and order across a larger held-out sample.

```sh
python -m tinker_workflows.evaluation.experiments.few_shot.run /tmp/few-shot-rollouts
python -m tinker_workflows.evaluation.experiments.few_shot.plot /tmp/few-shot-rollouts
```
