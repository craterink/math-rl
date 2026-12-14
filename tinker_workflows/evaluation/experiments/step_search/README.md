# Does selecting promising prefixes improve parallel math search?

Qwen3.5-4B starts four trajectories per GSM8K question at temperature 0.7. Every 100 generated tokens, GPT-OSS-120B reads the question and unfinished prefixes and returns the indices of the two it would continue. The prompt asks for arithmetic consistency, progress, and distinct approaches. The judge sees neither the reference answer nor the grader. Each surviving prefix gets two independently seeded continuations.

We compare the judge with two controls: continuing every trajectory independently and randomly selecting survivors on the same schedule. All three use the same worked example, thinking mode, generator seeds by question, round and slot, and 1,024-token depth cap. Finished branches retain their slots; if fewer than four remain active we retain half, rounded up. Pass@4 credits any correct final visible box across the four terminal branches. Duplicate descendants can reduce diversity.

Each API call continues from the exact generated token IDs. The generator gets at most 4,096 new tokens per question in every arm. Input totals count resubmitted prefixes, which may benefit from serving caches. Judge inputs and outputs add cost and sequential latency. Tokens from the two model families have different prices.

On the first 16 GSM8K test questions, judge selection retained every solve from independent sampling and added one (question 9). It saved 965 generator output tokens while adding 16,724 output tokens from the larger judge. One extra solve in this small pilot leaves the benefit uncertain.

| Selection every 100 tokens | Questions solved | Correct terminal branches | Generator output tokens | Judge input / output tokens |
| --- | ---: | ---: | ---: | ---: |
| Independent | 5/16 | 15/64 | 60,489 | 0 / 0 |
| Random survivors | 4/16 | 16/64 | 59,656 | 0 / 0 |
| GPT-OSS-120B survivors | 6/16 | 18/64 | 59,524 | 325,903 / 16,724 |

Counts cover the completed comparison. Setup retries also consumed tokens before fixing the judge prompt to label candidate indices explicitly. This pilot uses a prompted judge as a process scorer and measures oracle coverage. A trained process reward model or a final answer selector would be separate comparisons.

To reproduce the pilot, run both commands from the repository root.

```sh
python -m tinker_workflows.evaluation.experiments.step_search.run /tmp/step-search --limit 16
python -m tinker_workflows.evaluation.experiments.step_search.report /tmp/step-search
```
