# When does temperature help math search?

Temperature controls how often a decoder departs from its most likely next token. On math problems, does that exploration uncover solutions, and when does it disrupt a promising derivation? We compare two ways to scale inference: increasing the number of attempts and giving each attempt more room to finish.

## Where does performance drop?

![GSM8K pass@4 for three Qwen models](temperature.svg)

With four 1,024-token attempts per question, the Qwen curves show a broad middle range followed by a steep decline as temperature approaches 1.5. On these 32 GSM8K questions, Qwen3.5-4B benefits from moderate sampling over greedy retries. The 9B curve also improves, while the 35B-A3B curve is comparatively flat through T = 1.25. All three score zero at T = 2. Each point uses the same worked example and questions; lines connect measured temperatures.

![GPT-OSS-20B pass@1 and pass@4 on GSM8K and MATH level 3](gpt-difficulty.svg)

GPT-OSS-20B sustains four-attempt coverage further into the high-temperature range. At T = 1.5 it still solves 22/32 on GSM8K and 23/32 on a seeded sample of MATH-500 level-3 questions. At T = 2 it solves none on either set. The families share a high-temperature decline, but its location and severity vary. These checkpoints differ in architecture, training and baseline accuracy, so the comparison leaves open whether greater capability itself extends the useful range.

## Does parallel sampling favor a different temperature?

![Qwen3.5-4B pass@k by number of attempts, including the greedy baseline](pass-at-k.svg)

Hold each attempt to 1,024 tokens and let a question count as solved if any attempt produces the correct final box. Four greedy retries repeat the same seven solves. At T = 0.5, four draws solve 14 questions, recovering eight greedy misses while losing one greedy success. More attempts give alternative continuations a chance to finish, and also increase the total token allowance.

![Qwen3.5-4B pass@1, pass@4 and pass@16 across decoding temperatures](parallel-search.svg)

Sixteen attempts raised coverage, but the broad middle **did not resolve into a clear medium-high-temperature peak**. Qwen3.5-4B solved 19/32 at T = 0.4 and 0.5, 17/32 at 0.1 and 0.7, and 18/32 at 1.3. At 1.5 it still found three solutions; from 1.6 through 2.0 it found none. A one-question difference moves the curve by 3.1 percentage points.

We sampled 16 attempts per question at each nonzero temperature in increments of 0.1. The figure estimates pass@1 and pass@4 over subsets of those same 16 draws. The greedy reference uses the observed deterministic result. Three outputs at T = 1.4 failed serving-format conversion on retry and counted as misses under the visible-answer grader.

## One long attempt or four short ones?

![Qwen3.5-4B questions solved under a shared 4,096-token allowance](budget.svg)

When the **total allowance** is fixed at 4,096 tokens per question, one greedy attempt solved **22/32** and used about **2,139 generated tokens per question**. Four 1,024-token attempts solved 12–15/32 across the four temperatures shown and used about 3,800 tokens per question when all four ran. On this sample, room to finish was worth more than four fresh starts. Greedy itself was not essential: one long attempt at T = 0.7 solved 27/32.

The dotted reference is the single measured long greedy run. The other three curves vary temperature. Parallel attempts can reduce wall-clock latency; these measurements cover correctness and token use only.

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


## Future directions

- **Which problems need exploration?** Repeat the allocation comparison on harder problems near each model’s capability limit. Count the questions short sampled attempts rescue after a long greedy miss, and the questions they lose.
- **Can RL change the useful temperature range?** Fine-tune identical starting checkpoints with rollout temperatures of 1 and 1.25. Sweep decoding temperature for both, and compare accuracy and grading failures against training updates and sampled training tokens.
- **Can high-temperature training buy lower latency?** Give the trained models the same total output allowance, split between one long attempt and several short parallel searches. Measure wall-clock time and accuracy with a specified answer-selection rule so the comparison includes the cost of choosing a solution.
