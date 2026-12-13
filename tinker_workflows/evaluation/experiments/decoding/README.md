# When does temperature help math search?

![Qwen3.5-4B pass@k on GSM8K, by number of attempts](pass-at-k.svg)

On the same 32 GSM8K questions, every attempt had a 1,024-token limit. Greedy retries repeated the same answers and solved seven questions. At temperature 0.5, four attempts solved 14: eight greedy misses were recovered and one greedy success was lost. At temperature 2, outputs sometimes became incoherent, and none of the 128 attempts delivered a gradable box. [Greedy formatting loops](#when-greedy-gets-stuck) · [Search on harder questions](#can-sampling-rescue-a-hard-question) · [Examples from the same prompt](#what-divergence-looks-like)

## Where does performance drop?

![GSM8K pass@4 for Qwen3.5-4B, Qwen3.5-9B and Qwen3.6-35B-A3B](temperature.svg)

Each point counts questions solved at least once in four attempts. All models used the first 32 GSM8K test items, the same worked example, seeds 0–3 and the same per-attempt cap. We measured 4B at 24 temperatures and each larger model at eight. Lines connect measured points. An unparseable model response counts as a miss.

At temperature 1, 4B solved 12/32, 9B solved 18/32 and 35B-A3B solved 11/32. At temperature 2 the same models solved 0, 0 and 0 respectively. The 35B-A3B checkpoint uses a mixture of experts with 3B active parameters; the curves compare released checkpoints under a short output cap.

## Can sampling rescue a hard question?

We screened 24 randomly drawn MATH-500 problems at temperature 0.1. Qwen3.5-4B missed ten twice. On the first eight misses in draw order, we gave both models four fresh attempts per temperature, each capped at 4,096 tokens. Raising temperature from 0.1 to 0.75 took 4B from **one to two solves** and 9B from **two to four**. At 1.25 they fell to zero and two. Most attempts hit the cap. Eight questions selected on 4B are too few to establish a general size effect. [Fresh-seed comparison on MATH levels 3–5](hard-math.md)

## One long attempt or four short ones?

On GSM8K at temperature 0.5, we gave 4B the same 4,096-token allowance per question. **One long attempt solved 22/32**, including all 14 solved by four short attempts. It also used 39% fewer generated tokens (73,528 versus 121,364). The short strategy spent much of its budget restarting: 91 of 128 attempts hit their 1,024-token cap.

## What divergence looks like

GSM8K item 10 asks for total downloads across three months. The answer is 366. These are verbatim excerpts from Qwen3.5-4B, seed 0, with the same prompt and cap.

**Greedy** reached the right number but exhausted its budget preparing to answer. All four runs repeated this ending:

```text
Result: 366.

    Calculation is solid.

    Final check of the prompt requirements: "Write your answer in \boxed{} format."

    Ready to write.
```

**Temperature 0.5** delivered a visible answer in 969 tokens:

```text
    $$60 + 180 + 126 = 366$$

\boxed{366}
```

**Temperature 2** lost coherence near the start of its reasoning:

```text
Thinking Process:

1.  **_LENGTHжание当年中有 Innenaner_handling(tuple.acquire_queryizare "Proyect URL))^zukMaterialURL.AmountTubeabبعادTu뜻рованныхPatterngg"url TTC表现为;</ อัน جاه国家机关 );而入抵抗已經.Gu
```

## When greedy gets stuck

Two Qwen3.5-4B traces show the same decision reopening *within one attempt*. Both had already computed the correct price. On each question, all four greedy attempts repeated the same trajectory and hit the 1,024-token cap without a visible boxed answer.

**Cynthia’s ice cream · $16**

```text
Actually, "how much" implies currency. I will write `\boxed{16}`. Wait, no, usually money answers include the symbol. Let's write `\boxed{16}`. No, let's write `\boxed{\$16}`. It's more accurate.
```

**Mishka’s clothing · $243**

```text
Actually, looking at the first prompt, it was a count. This is a monetary sum. I will write `\boxed{243}`. Or `\boxed{243.00}`. Let's just use `\boxed{243}`. Wait, checking the calculation again.
```

These are two observed examples of formatting rumination. The count of capped attempts alone cannot tell us how common this behavior is.

## Can one rare token rescue a trajectory?

On Janet’s egg problem, a successful temperature-0.5 trajectory reached “The” at the end of a formatting checklist. Its next token was ` final` (6.9% by the returned logprob); the top alternative was ` user` (84.3%). We fixed the first 309 generated tokens, forced one of those two continuations, then sampled the rest with matched seeds and the original 1,024-token total cap.

Of four candidate forks tested on successful trajectories, this looked most promising: **23/24** solves after “The final” versus **18/24** after “The user.” On **64 fresh seed pairs** it was **43/64 versus 45/64**. The rare token rescued 12 seeds but lost 14 others. A one-token change could flip an individual completion; the apparent average advantage did not replicate on this prefix.

## Where does a successful trajectory become less predictable?

![Qwen3.5-4B rolling surprisal across six successful GSM8K completions](surprisal.svg)

We replayed two GSM8K items that succeeded at all three temperatures, holding the seed fixed within each item. Each strip shows the mean of −log₂(p) over 24 consecutive sampled tokens, using Tinker’s returned log probabilities. Teal marks the end of reasoning. White space beyond each strip reflects different completion lengths.

On the sprint problem at temperature 1.25, the darkest window contains the garbled phrase “Rest surices”; the model still delivered the correct final answer, 540. A pale window contains routine multiplication. These contrasts locate predictable execution and candidate exploration. Surprisal alone cannot distinguish a useful alternative strategy from a wording glitch.

## Can the first non-greedy token rescue a capped trajectory?

![Qwen3.5-4B first-disagreement interventions with rolling surprisal](first-disagreement.svg)

Six of 32 GSM8K items met both criteria: greedy decoding hit the 1,024-token cap without a correct final box, and at least one of four temperature-1 attempts stopped with a correct box. For each item we took the lowest successful seed. At the first differing generated token ID (diamond), we substituted the sampled token, then decoded greedily for the remaining budget. Colors describe the successful temperature-1 reference; the label at right grades the intervention.

**Four of six recovered.** In all four, the very first generated token changed from `Thinking` to `The`. Janet’s egg problem then finished correctly in 436 tokens. The two unsuccessful primary interventions occurred at positions 19 and 41 (1-based). Replaying the greedy token at each fork reproduced the entire original greedy output exactly.

Testing every successful reference seed yielded 6/10 successful substitutions, or 5/9 distinct item–prefix–token interventions after deduplicating one repeated fork. Five of the six items could be rescued by at least one substitution. This is conditional on observing a successful temperature-1 reference. Cap exhaustion alone does not diagnose rumination.
