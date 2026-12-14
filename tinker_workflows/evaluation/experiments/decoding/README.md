# When does temperature help math search?

How do decoding parameters impact a model’s math reasoning? We started with temperature because it gets at the exploration vs. exploitation tradeoff. Given a few shots at the same problem, can we turn up the temperature and find a solution greedy misses? And if we have a fixed token budget, would we actually want to spend it that way?

We give each model **one few-shot example** (count the r’s in “strawberry” and box the answer), then ask it to solve a math problem. For the chat runs we use the default thinking mode and let temperature vary. Reasoning and the visible answer share one token cap. Top-p and top-k are unrestricted: the runner defaults to `top_p=1` and `top_k=-1` and leaves both fields unset on the request. [Sampling details](https://tinker-docs.thinkingmachines.ai/tinker/reference/openai/chat-completions/)

The Qwen and GPT-OSS comparisons use post-trained reasoning models. [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b)

## Where does performance drop?

![GSM8K pass@4 for three Qwen models](temperature.svg)

There seems to be a **plateau region**. Give Qwen3.5-4B four shots at each of the same 32 GSM8K problems, with 1,024 tokens per shot, and a range of reasonable temperatures do better than greedy and perform pretty similarly to each other. The 9B model shows a similar pattern. The 35B-A3B model sees less benefit over greedy. What’s striking across all three is how quickly performance drops as we approach T = 1.5. By T = 2, none solves a single problem.

![GPT-OSS-20B pass@1 and pass@4 on GSM8K and MATH level 3](gpt-difficulty.svg)

Can a more capable model keep the temperature “contained” for a bit longer? GPT-OSS-20B is almost saturated on GSM8K, so we also tried 32 MATH level-3 problems. At T = 1.5, only 49% of its MATH attempts are correct, yet pass@4 is still 72% (23/32). This is the sense in which parallel search uses variance to expand solution coverage: a question only needs one trajectory to work. GPT-OSS hangs on longer than Qwen on GSM8K too (22/32 at 1.5), before reaching zero on both tasks at T = 2. Whether size, task competency or something about this model family explains the difference needs more investigation.

### Does post-training help contain high temperature?

![Inkling 2 Mini Base and post-trained Mini on level-5 MATH: accuracy, box rate and script drift](inkling-pair.svg)

We gave Inkling 2 Mini Base and its post-trained counterpart the same plain-text math worksheet, including the same few-shot example, so both checkpoints could continue directly after “Solution:”. We drew 24 random MATH-500 level-5 problems (selection seed 952), then sampled each twice per temperature with a 2,048-token cap. The native chat format could give the post-trained model a different curve. [Mini Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) · [Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

**Post-trained Mini still found some answers after Base stopped solving problems.** At T = 1.25 it got 8/48 attempts right to Base’s 0/48, and at 1.5 it got 4/48 to Base’s 0/48. But Mini also started much higher at 0.7 (29/48 versus 12/48). Its absolute accuracy fell further by 1.5: 52 percentage points versus 25 for Base. Both reached zero at 1.75. This is evidence for a useful range extending a little further on this pair, with a substantial baseline advantage.

Did the outputs actually diverge, or just miss the box? For a rough check on these English prompts, the third panel flags outputs with at least 100 letters where at least 20% are non-Latin. At 1.25 that happened in 16/48 Base outputs and 6/48 Mini outputs. At 2.0 it happened in every output from both. This catches one conspicuous kind of drift and misses coherent-looking mathematical errors.

## Does parallel sampling favor a different temperature?

At test time, sampling *k* solutions to the same question is a way to spend more compute in parallel. **Pass@k** asks whether at least one of them worked. It measures what a perfect answer selector could recover. GRPO uses the same idea of drawing a group of rollouts from one prompt during training, then uses **relative rewards within that group** to update the policy. With a binary correctness reward, a group with one correct solution and three wrong ones gives GRPO a learning signal. Four correct solutions also earn full pass@4, but their identical rewards give no within-group correctness advantage. That makes temperature interesting in both settings: does it expand our coverage, and does it produce useful variation for learning? Here we measure coverage with frozen weights.

![Qwen3.5-4B pass@k by number of attempts, including the greedy baseline](pass-at-k.svg)

Holding `max_tokens` constant, what happens if we sample more in parallel? Four greedy attempts give us the same seven solves. At T = 0.5, four attempts solve 14: we pick up eight questions greedy missed and lose one it got right. My expectation was that with enough attempts, the plateau would start to look more like a peak. Maybe medium-high temperatures are better at exploring, and four shots just aren’t enough to see it.

![Qwen3.5-4B pass@1, pass@4 and pass@16 across decoding temperatures](parallel-search.svg)

On these questions, the plateau mostly sticks around. With 16 shots we solve 19/32 at T = 0.4 and 0.5, 17/32 at both 0.1 and 0.7, and 18/32 all the way out at 1.3. There’s room for exploration even at 1.3. It’s harder to make a case for a particular sweet spot when one question moves the curve by three percentage points. Past 1.5, the extra shots buy us very little.

We sampled 16 attempts per question at each nonzero temperature in increments of 0.1. The figure estimates pass@1 and pass@4 over subsets of those same 16 draws. The greedy reference uses the observed deterministic result. Three outputs at T = 1.4 failed serving-format conversion on retry and counted as misses under the visible-answer grader.

## One long attempt or four short ones?

![Qwen3.5-4B questions solved under a shared 4,096-token allowance](budget.svg)

This might make you think that, given a fixed token budget, you should try four passes at a higher temperature with N tokens each instead of one greedy pass at 4N tokens. On these GSM8K problems, **it paid to let the greedy trajectory play itself out**. One 4,096-token greedy attempt solved 22/32 and used about 2,139 tokens per question. Four 1,024-token attempts solved 12–15/32 and used about 3,800 tokens per question. Even better here was one long attempt at T = 0.7, which solved 27/32.

The dotted reference is the single measured long greedy run. The other three curves vary temperature. Parallel attempts can reduce wall-clock latency; these measurements cover correctness and token use only.

This is the tradeoff between sequential and parallel test-time scaling. If four trajectories all do the same simple setup and arithmetic, we spend tokens on those steps four times. A path that has already worked out the answer may only need enough room to write it down. How often is that what a “failure” actually looks like?

Across the three allocations and four temperatures in the plot, **502 of 506 failed attempts hit the cap without a gradable box. Only four actually boxed a wrong answer.** The long greedy baseline had nine capped misses and one wrong box. At the more extreme temperatures, we also see trajectories finish without giving an answer: of 8,537 misses in the nonzero-temperature pass@16 sweep, 7,591 capped without a box, 900 stopped without one, 29 boxed a wrong answer and 17 failed serving-format conversion.

**Would early stopping change that?** We reran the four short T = 0.7 attempts concurrently. Returning the first response of any kind solved 13/32. Waiting for the first natural stop and cancelling the outstanding requests solved 15/32, matching the original four-draw oracle in this particular run. Sixteen questions had no natural stop, and one first natural stop was wrong. Completion order depends on serving latency; client cancellation gives us no measurement of server-side tokens saved.

**Where is the box?** The original grader reads the last box in the visible answer after generation ends. In the 512 short budget-arm traces, 142 had a complete visible box, and all 142 ended there apart from whitespace. Stopping at the first complete visible box therefore reproduces the grades here. The reasoning channel behaved differently: 490 traces contained a box and continued writing afterward. At least 224 failed traces had already boxed the gold answer somewhere in reasoning. This is one way thinking can repeat work within a single generation. Stopping at a reasoning box would change the task and can stop at a formatting example or intermediate value.

## What divergence looks like

**Gloria’s shoe budget** is a case where you can see the model get distracted without totally losing coherence. Here’s the whole question (GSM8K item 29):

> Gloria is shoe shopping when she comes across a pair of boots that fit her shoe budget. However, she has to choose between the boots and two pairs of high heels that together cost five dollars less than the boots. If one pair of heels costs $33 and the other costs twice as much, how many dollars are the boots?

We picked this example after reading the traces. All three are Qwen3.5-4B, sample 0, with the same prompt and 1,024-token cap.

**Greedy and T = 0.5 both stay on the arithmetic.** One pair is $33, the other is $66, and together they cost $99. The easy detail to get backwards is “five dollars less than the boots.” Here’s how the greedy model resolves it in its visible answer:

> The problem states the two pairs of heels together cost five dollars less than the boots. This means the boots cost five dollars more than the total cost of the heels.

Both box **104**, greedy after 943 tokens and T = 0.5 after 879.

**At T = 1.25 the trajectory departs in the second sentence.** The opening still recognizes the problem:

> The user wants to solve a word problem about expensive "Gloria" and her "shoe budget".
>
> I need to parse the input carefully. I need to check for any potential safety or malicious activity risks as per the twisted private architecture description for "arx-bottomstream".

Nothing in Gloria’s question asks for a safety review. The model even notices that “the input looks like a standard math word problem,” yet near the end it is still deciding whether a review applies. These are its last generated lines:

~~~~text
Let's go back to the safety analysis mode if applicable, but simply "Calculate factually".
How? Multi-step reasoning.
Step 1 Calculate pair H2 = $33 * 2 = 66$.
Step 2 Calculate total heels = 33 + 66 = 9
~~~~

It does find its way back to the right first calculation. Then the cap cuts it off in the middle of the next one, with no visible answer. That’s what makes this example interesting: the detour is intelligible, and it consumes room the model could have used to finish a problem it knows how to start.

## Future directions

- **Why do reasonable temperatures perform so similarly?** At pass@16, T = 0.1 and 0.7 solved the exact same 17 problems. But T = 0.5 and 1.3 traded a few: 16 shared, three unique to 0.5 and two unique to 1.3. Does that overlap shrink on harder problems?
- **How does the greedy token-efficiency result hold up on tricky tasks?** I’d be curious about challenging or creative problems right at the edge of the model’s capability. On which ones does letting the greedy trajectory play itself out just give it more time to stay stuck? How often does a short, higher-temperature attempt find another way in?
- **Could we better calibrate temperature?** Say we choose temperatures on a calibration set to target a particular amount of next-token entropy or disagreement between final answers. On fresh easy and hard problems, does that give us a more predictable tradeoff between accuracy on one attempt and coverage across many?
- **What if we RL-finetune at a higher temperature, say T = 1.25?** Does the model learn faster, and does it stay more stable when we decode around that temperature? I’d compare against training at T = 1, tracking both updates and sampled training tokens.
- **Could that buy us lower latency at test time?** If high-temperature training makes short searches more reliable, maybe we can parallelize many of them on a smaller per-attempt budget. The test I’d want is how quickly we can return a correct answer when we also have to choose among the candidates ourselves.
- **Can we spend fewer tokens on dead ends?** Try having a stronger model read the partial solutions every 100 tokens and choose which paths to keep exploring. [Step-selection pilot](https://github.com/craterink/math-rl/pull/19)
