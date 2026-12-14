# When does temperature help math search?

![Qwen3.5-4B pass@k on GSM8K, by number of attempts](pass-at-k.svg)

On the same 32 GSM8K questions, every attempt had a 1,024-token limit. Greedy retries repeated the same answers and solved seven questions. At temperature 0.5, four attempts solved 14: eight greedy misses were recovered and one greedy success was lost. At temperature 2, outputs sometimes became incoherent, and none of the 128 attempts delivered a gradable box. [Compare outputs on the same prompt.](#what-divergence-looks-like)

## Where does performance drop?

![GSM8K pass@4 for three Qwen models and GPT-OSS-20B](temperature.svg)

Each point counts questions solved at least once in four attempts. All models used the first 32 GSM8K test items, the same worked example, seeds 0–3 and the same per-attempt cap. We measured Qwen3.5-4B at 24 temperatures, the larger Qwen models at eight and GPT-OSS-20B at six. Each model used its default chat renderer. Solid blue curves show Qwen, with a distinct marker for each size. Dashed orange shows GPT-OSS-20B. It solved 32/32 through temperature 1.25, then 22/32 at 1.5 and 0/32 at 2. Lines connect measured points. An unparseable model response counts as a miss.

At temperature 1, 4B solved 12/32, 9B solved 18/32 and 35B-A3B solved 11/32. At temperature 2 the same models solved 0, 0 and 0 respectively. The 35B-A3B checkpoint uses a mixture of experts with 3B active parameters; the curves compare released checkpoints under a short output cap.

![GPT-OSS-20B pass@1 and pass@4 on GSM8K and MATH level 3](gpt-difficulty.svg)

On 32 randomly selected MATH-500 level-3 questions (selection seed 952), GPT-OSS-20B had more room to vary. At temperatures 0 through 1.25, pass@4 stayed between 29/32 and 30/32, while single-attempt accuracy slipped from 115/128 to 108/128. At 1.5, just 63/128 attempts were correct, but four attempts still covered 23/32 questions. Both benchmarks used the same temperatures, prompt template, seeds 0–3 and 1,024-token cap.

## One long attempt or four short ones?

![Questions solved and actual tokens used under three equal-budget allocations](budget.svg)

On the same 32 GSM8K questions, one long attempt solved the most questions and used the fewest generated tokens at all four temperatures. The widest observed lead over four short attempts was 12 questions, at both 0.1 and 0.7. At 0.7, one attempt solved 27/32 with 1,938 generated tokens per question on average. Four attempts solved 15/32 with 3,784 tokens per question; 90/128 short attempts hit the cap. Each strategy could spend 4,096 tokens, and all allocated attempts ran even if an earlier one was correct.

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

At 1.25 the second sentence introduces an unrelated safety review, followed by claims about text absent from the prompt. Other questions at 1.25 retain their arithmetic plan, as the fabric and sprint examples below show.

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
