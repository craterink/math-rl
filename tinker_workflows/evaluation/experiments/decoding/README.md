# When does temperature help math search?

![Qwen3.5-4B pass@k on GSM8K, by number of attempts](pass-at-k.svg)

On the same 32 GSM8K questions, every attempt had a 1,024-token limit. Greedy retries repeated the same answers and solved seven questions. At temperature 0.5, four attempts solved 14: eight greedy misses were recovered and one greedy success was lost. At temperature 2, outputs sometimes became incoherent, and none of the 128 attempts delivered a gradable box. [Compare outputs on the same prompt.](#what-divergence-looks-like)

## Where does performance drop?

![GSM8K pass@4 for three Qwen models and GPT-OSS-20B](temperature.svg)

Each point counts questions solved at least once in four attempts. All models used the first 32 GSM8K test items, the same worked example, seeds 0–3 and the same per-attempt cap. We measured Qwen3.5-4B at 24 temperatures, the larger Qwen models at eight and GPT-OSS-20B at six. Each model used its default chat renderer. Solid blue curves show Qwen, with a distinct marker for each size. Dashed orange shows GPT-OSS-20B. It solved 32/32 through temperature 1.25, then 22/32 at 1.5 and 0/32 at 2. Lines connect measured points. An unparseable model response counts as a miss.

At temperature 1, 4B solved 12/32, 9B solved 18/32 and 35B-A3B solved 11/32. At temperature 2 the same models solved 0, 0 and 0 respectively. The 35B-A3B checkpoint uses a mixture of experts with 3B active parameters; the curves compare released checkpoints under a short output cap.

## One long attempt or four short ones?

![Questions solved and actual tokens used under three equal-budget allocations](budget.svg)

On GSM8K at temperature 0.5, we gave 4B the same 4,096-token allowance per question. **One long attempt solved 22/32**, including all 14 solved by four short attempts. It also used 39% fewer generated tokens (73,528 versus 121,364). Two 2,048-token attempts solved 20/32 and used 95,692 tokens. The short strategy spent much of its budget restarting: 91 of 128 attempts hit their 1,024-token cap.

## What divergence looks like

These are paired excerpts from Qwen3.5-4B on GSM8K. Each uses sample 0, the same worked example and a 1,024-token cap. At 1.25 the downloads and fabric answers still come out correctly. On the sprint problem, the model computes 540 meters, then starts a second derivation and runs out of tokens. These are the same three questions and seeds as before.

<details>
<summary>Three months of downloads</summary>

A new program had 60 downloads in the first month. The number of downloads in the second month was three times as many as the downloads in the first month, but then reduced by 30% in the third month. How many downloads did the program have total over the three months?

**T = 0 · 1,024 tokens · no gradable answer** — final answer excerpt

~~~~text
Here is the step-by-step calculation:

1.  **First Month:** The program had **60** downloads.
2.  **Second Month:** The downloads were three times the first month.
    $$60 \times 3 = 180$$ downloads.
3.  **
~~~~

**T = 0.5 · 969 tokens · graded correct** — final answer excerpt

~~~~text
is the step-by-step calculation:

1.  **First Month:** The program had **60** downloads.
2.  **Second Month:** The downloads were three times as many as the first month.
    $$60 \times 3 = 180 \text{ downloads}$$
3.  **Third Month:** The downloads were reduced by 30% compared to the second month.
    First, calculate the reduction: $30\% \text{ of } 180 = 0.30 \times 180 = 54$.
    Then, subtract the reduction from the second month's total: $180 - 54 = 126$ downloads.
    (Alternatively, $70\% \text{ of } 180 = 0.70 \times 180 = 126$).
4.  **Total Downloads:** Add the downloads from all three months.
    $$60 + 180 + 126 = 366$$

\boxed{366}
~~~~

**T = 1.25 · 960 tokens · graded correct**

~~~~text
Here is the step-by-step calculation to find the total downloads:

1.  **First Month:** The problem states there were **60** downloads.
2.  **Second Month:** The downloads were three times as many as the first month.
    $$60 \times 3 = 180$$ downloads.
3.  **Third Month:** The downloads were reduced by 30% from the second month (180).
    *   Find 30% of 180: $180 \times 0.30 = 54$
    *   Subtract this from the previous month's total: $180 - 54 = 126$ downloads.
4.  **Total Over Three Months:** Sum the downloads from all three months.
    $$60 + 180 + 126 = 366$$

\boxed{366}
~~~~

</details>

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
