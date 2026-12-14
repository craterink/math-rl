# When does temperature help math search?

How do decoding parameters impact a model’s math reasoning? We started with temperature because it gets at the exploration vs. exploitation tradeoff. Given a few shots at the same problem, can we turn up the temperature and find a solution greedy misses? And if we have a fixed token budget, would we actually want to spend it that way?

We give each model **one few-shot example** (count the r’s in “strawberry” and box the answer), then ask it to solve a math problem. We use the default thinking mode and let temperature vary. Reasoning and the visible answer share one token cap. Top-p and top-k are unrestricted: the runner defaults to `top_p=1` and `top_k=-1` and leaves both fields unset on the request. [Sampling details](https://tinker-docs.thinkingmachines.ai/tinker/reference/openai/chat-completions/)

We use four post-trained reasoning models. [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) · [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [GPT-OSS-20B](https://huggingface.co/openai/gpt-oss-20b)

## Where does performance drop?

![GSM8K pass@4 for three Qwen models](temperature.svg)

There seems to be a **plateau region**. Give Qwen3.5-4B four shots at each of the same 32 GSM8K problems, with 1,024 tokens per shot, and a range of reasonable temperatures do better than greedy and perform pretty similarly to each other. The 9B model shows a similar pattern. The 35B-A3B model sees less benefit over greedy. What’s striking across all three is how quickly performance drops as we approach T = 1.5. By T = 2, none solves a single problem.

![GPT-OSS-20B pass@1 and pass@4 on GSM8K and MATH level 3](gpt-difficulty.svg)

Can a more capable model keep the temperature “contained” for a bit longer? GPT-OSS-20B is almost saturated on GSM8K, so we also tried 32 MATH level-3 problems. At T = 1.5, only 49% of its MATH attempts are correct, yet pass@4 is still 72% (23/32). This is the sense in which parallel search uses variance to expand solution coverage: a question only needs one trajectory to work. GPT-OSS hangs on longer than Qwen on GSM8K too (22/32 at 1.5), before reaching zero on both tasks at T = 2. Whether size, task competency or something about this model family explains the difference needs more investigation.

## Does parallel sampling favor a different temperature?

![Qwen3.5-4B pass@k by number of attempts, including the greedy baseline](pass-at-k.svg)

Holding `max_tokens` constant, what happens if we sample more in parallel? Four greedy attempts give us the same seven solves. At T = 0.5, four attempts solve 14: we pick up eight questions greedy missed and lose one it got right. My expectation was that with enough attempts, the plateau would start to look more like a peak. Maybe medium-high temperatures are better at exploring, and four shots just aren’t enough to see it.

![Qwen3.5-4B pass@1, pass@4 and pass@16 across decoding temperatures](parallel-search.svg)

On these questions, the plateau mostly sticks around. With 16 shots we solve 19/32 at T = 0.4 and 0.5, 17/32 at both 0.1 and 0.7, and 18/32 all the way out at 1.3. There’s room for exploration even at 1.3. It’s harder to make a case for a particular sweet spot when one question moves the curve by three percentage points. Past 1.5, the extra shots buy us very little.

We sampled 16 attempts per question at each nonzero temperature in increments of 0.1. The figure estimates pass@1 and pass@4 over subsets of those same 16 draws. The greedy reference uses the observed deterministic result. Three outputs at T = 1.4 failed serving-format conversion on retry and counted as misses under the visible-answer grader.

## One long attempt or four short ones?

![Qwen3.5-4B questions solved under a shared 4,096-token allowance](budget.svg)

This might make you think that, given a fixed token budget, you should try four passes at a higher temperature with N tokens each instead of one greedy pass at 4N tokens. On these GSM8K problems, **it paid to let the greedy trajectory play itself out**. One 4,096-token greedy attempt solved 22/32 and used about 2,139 tokens per question. Four 1,024-token attempts solved 12–15/32 and used about 3,800 tokens per question. Even better here was one long attempt at T = 0.7, which solved 27/32.

The dotted reference is the single measured long greedy run. The other three curves vary temperature. Parallel attempts can reduce wall-clock latency; these measurements cover correctness and token use only.

This is the tradeoff between sequential and parallel test-time scaling. If four trajectories all do the same simple setup and arithmetic, we spend tokens on those steps four times. On the downloads question below, both trajectories have already worked out 366. What one of them needs at that point is enough room to finish writing the answer. How often is that what a “failure” actually looks like?

Across the three allocations and four temperatures in the plot, **502 of 506 failed attempts hit the cap without a gradable box. Only four actually boxed a wrong answer.** The long greedy baseline had nine capped misses and one wrong box. At the more extreme temperatures, we also see trajectories finish without giving an answer: of 8,537 misses in the nonzero-temperature pass@16 sweep, 7,591 capped without a box, 900 stopped without one, 29 boxed a wrong answer and 17 failed serving-format conversion.

**Would early stopping change that?** We reran the four short T = 0.7 attempts concurrently. Returning the first response of any kind solved 13/32. Waiting for the first natural stop and cancelling the outstanding requests solved 15/32, matching the original four-draw oracle in this particular run. Sixteen questions had no natural stop, and one first natural stop was wrong. Completion order depends on serving latency; client cancellation gives us no measurement of server-side tokens saved.

**Where is the box?** The original grader reads the last box in the visible answer after generation ends. In the 512 short budget-arm traces, 142 had a complete visible box, and all 142 ended there apart from whitespace. Stopping at the first complete visible box therefore reproduces the grades here. The reasoning channel behaved differently: 490 traces contained a box and continued writing afterward. At least 224 failed traces had already boxed the gold answer somewhere in reasoning. This is one way thinking can repeat work within a single generation. Stopping at a reasoning box would change the task and can stop at a formatting example or intermediate value.

## What divergence looks like

On the downloads question, greedy and T = 0.5 open with the same month-by-month plan. The first wording difference is “wants to know” versus “wants to find.” Both work out 366. The greedy answer runs out of space while formatting it. That pair tells us about the output cap; its opening offers little evidence for a different search strategy.

A clearer early departure occurs on **Gloria’s shoe budget** (GSM8K item 29). Here are the beginnings of sample 0 under the same prompt and cap. This example was selected after inspecting the traces.

Gloria is shoe shopping when she comes across a pair of boots that fit her shoe budget. However, she has to choose between the boots and two pairs of high heels that together cost five dollars less than the boots. If one pair of heels costs $33 and the other costs twice as much, how many dollars are the boots?

**T = 0 · 943 tokens · graded correct**

~~~~text
Thinking Process:

1.  **Analyze the Request:** The user wants to solve a word problem about shoe prices and find the cost of the boots. The final answer must be in `\boxed{}` format.

2.  **Break Down the Problem:**
    *   **Item 1:** Boots (Cost = $B$)
    *   **Item 2:** Pair of high heels (Cost = $H_1$)
    *   **Item 3:** Pair of high heels (Cost = $H_2$)
    *   **Condition 1:** The two pairs of heels together cost five dollars less than the boots.
~~~~

**T = 0.5 · 879 tokens · graded correct**

~~~~text
The user wants to solve a word problem about shoe prices.

**1. Identify the goal:**
Find the cost of the boots.

**2. Extract the given information:**
*   There are three items: Boots, Pair of Heels A, Pair of Heels B.
*   The two pairs of heels together cost $5 less than the boots.
*   One pair of heels costs $33.
*   The other pair of heels costs twice as much as the $33 pair.

**3. Set up the equations:**
*   Let $B$ be the cost of the boots.
~~~~

**T = 1.25 · 1,024 tokens · graded incorrect**

~~~~text
The user wants to solve a word problem about expensive "Gloria" and her "shoe budget".
I need to parse the input carefully. I need to check for any potential safety or malicious activity risks as per the twisted private architecture description for "arx-bottomstream".

Wait, looking at the current prompt, there isn't any specific pattern to reject "t国企改革 is wildfire".
However, the input looks like a standard math word problem.
~~~~

The interesting thing at T = 1.25 is how early the model gets distracted **without totally losing coherence**. By the second sentence it has jumped from Gloria’s shoe budget into a safety review. You can still follow what it’s saying. It’s just pursuing a completely different question, even checking for text that was never in the prompt. That’s a more revealing example of divergence than the gibberish at T = 2.

<details>
<summary>Bolts of fabric</summary>

A robe takes 2 bolts of blue fiber and half that much white fiber.  How many bolts in total does it take?

**T = 0 · 541 tokens · graded correct** — final answer excerpt

~~~~text
The robe takes 2 bolts of blue fiber.
It takes half that much white fiber, which is $2 / 2 = 1$ bolt.

Total bolts = 2 (blue) + 1 (white) = 3 bolts.

\boxed{3}
~~~~

**T = 0.5 · 488 tokens · graded correct** — final answer excerpt

~~~~text
The robe takes 2 bolts of blue fiber.
It takes half that much white fiber, which is $2 \div 2 = 1$ bolt.
Total bolts = $2 + 1 = 3$.

\boxed{3}
~~~~

**T = 1.25 · 708 tokens · graded correct**

~~~~text
To find the total number of bolts required, we need to add the number of bolts of blue fiber to the number of bolts of white fiber.

1.  **Blue fiber:** 2 bolts.
2.  **White fiber:** Half that much than blue (half of 2), which is 1 bolt.
3.  **Total:** $2 \text{ (blue)} + 1 \text{ (white)} = 3 \text{ bolts}$.

\boxed{3}
~~~~

</details>

<details>
<summary>Weekly sprint distance</summary>

James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week?

**T = 0 · 559 tokens · graded correct** — final answer excerpt

~~~~text
To find the total meters James runs in a week, we can break it down into steps:

1.  **Calculate the distance run in one session:**
    James runs 3 sprints, and each sprint is 60 meters.
    $$3 \text{ sprints} \times 60 \text{ meters/sprint} = 180 \text{ meters}$$

2.  **Calculate the total distance run in a week:**
    He runs this session 3 times a week.
    $$180 \text{ meters/session} \times 3 \text{ sessions/week} = 540 \text{ meters}$$

\boxed{540}
~~~~

**T = 0.5 · 574 tokens · graded correct** — final answer excerpt

~~~~text
To find the total meters James runs in a week, we can break down the calculation:

1.  **Calculate the distance per session:**
    James runs 3 sprints, and each sprint is 60 meters.
    $3 \text{ sprints} \times 60 \text{ meters/sprint} = 180 \text{ meters}$ per session.

2.  **Calculate the total distance per week:**
    He runs this session 3 times a week.
    $180 \text{ meters/session} \times 3 \text{ sessions/week} = 540 \text{ meters}$ per week.

\boxed{540}
~~~~

**T = 1.25 · 219 tokens · hit the cap without a visible answer**

~~~~text
, based on the given information. The answer needs to be in `\boxed{}` format.

2.  **Extract Information:**
    *   Frequency: 3 times a week.
    *   Sprints per session: 3 sprints.
    *   Distance per sprint: 60 meters.

3.  **Calculate Steps:**
    *   First, calculate the total meters run in one session (one "time" of running).
        *   3 sprints * 60 meters/sprint = 180 meters.
    *   Second, calculate the total meters run in a week.
        *   180 meters/session * 3 sessions/week = 540 meters.

    *   Alternatively, calculate total sprints first:
        *   3 sPT / PER WEEK
        *   3 SPREE ? ->
~~~~

</details>


## Exploring other parallel test-time scaling methods

A stronger model can select which partial solutions receive more tokens. In a 16-question GSM8K pilot, GPT-OSS-120B inspected four Qwen3.5-4B paths every 100 generated tokens, kept two and branched them again. The judged search solved 6/16, independent draws solved 5/16 and random pruning solved 4/16. The judge added 325,903 input and 16,724 output tokens for one additional solve over independent draws. This pilot uses an LLM as a step selector; a trained process reward model could have a different cost profile. [Step-selection experiment](https://github.com/craterink/math-rl/pull/19)

Prompt examples can also change how a search budget is spent. On eight level-5 MATH questions at T = 1.35, moving from zero to four worked examples reduced capped attempts from 22/32 to 7/32 while pass@4 stayed at 3/8. Finishing more often did not guarantee a usable answer. [Zero-, one-, two- and four-example experiment](https://github.com/craterink/math-rl/pull/20)

## Future directions

- **Why do reasonable temperatures perform so similarly?** At pass@16, T = 0.1 and 0.7 solved the exact same 17 problems. But T = 0.5 and 1.3 traded a few: 16 shared, three unique to 0.5 and two unique to 1.3. Does that overlap shrink on harder problems?
- **How does the greedy token-efficiency result hold up on tricky tasks?** I’d be curious about challenging or creative problems right at the edge of the model’s capability. On which ones does letting the greedy trajectory play itself out just give it more time to stay stuck? How often does a short, higher-temperature attempt find another way in?
- **Could we better calibrate temperature?** Say we choose temperatures on a calibration set to target a particular amount of next-token entropy or disagreement between final answers. On fresh easy and hard problems, does that give us a more predictable tradeoff between accuracy on one attempt and coverage across many?
- **What if we RL-finetune at a higher temperature, say T = 1.25?** Does the model learn faster, and does it stay more stable when we decode around that temperature? I’d compare against training at T = 1, tracking both updates and sampled training tokens.
- **Could that buy us lower latency at test time?** If high-temperature training makes short searches more reliable, maybe we can parallelize many of them on a smaller per-attempt budget. The test I’d want is how quickly we can return a correct answer when we also have to choose among the candidates ourselves.
