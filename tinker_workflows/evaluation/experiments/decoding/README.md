# How does temperature affect math reasoning?

[Experiments index](../../README.md#experiments) · [Experiment details](EXPERIMENTS.md) · [Notion writeup](https://app.notion.com/p/4367078344fe81e485dcec483434aebc)

## Temperature sampling encourages exploration

Temperature is a tuning knob that at high values encourages sampling trajectories to travel along less-likely paths, and so is a test-time parameter that encourages exploration vs. exploitation. Compared to greedy and low-temperature sampling, moderate-temperature sampling generally increases the chances that rollouts find a solution in a fixed amount of tokens (using too high a temperature causes divergence):

![Qwen3.5-4B pass@k by number of attempts](pass-at-k.svg)

[See experiment details for this section.](EXPERIMENTS.md#does-parallel-sampling-favor-a-different-temperature)

In the lens of test-time scaling, temperature sampling in theory enables parallel rollouts to explore the trajectory space more creatively and find a solution. This doesn’t mean that one should always parallelize, though — in my tests it seemed like a single greedy solution generally costs fewer total tokens than a parallel sweep at higher temperature.

![Qwen3.5-4B questions solved under a shared 4,096-token allowance](budget.svg)

This is the tradeoff between sequential and parallel test-time scaling. If four trajectories all do the same simple setup and arithmetic, we spend tokens on those steps four times, and potentially hit truncation every time before writing the answer down. I’d be curious to understand in what condition this tradeoff folds the other way — I wonder if for difficult problems that require more creativity, you *need* to explore in parallel and at high temperatures, because in a single trace you might end up going down the wrong rabbit hole. ([This paper](https://arxiv.org/abs/2510.02611) finds that different temperatures solve different problems, and sampling across temperatures increases pass@k.)

## Phase transitions

Interestingly, temperature doesn’t control the exploration-exploitation tradeoff smoothly — there are phase transitions, starting with a small region of mode collapse as seen in greedy sampling (T=0), followed by a wide plateau of effective operation (T in \~\[0.1, 1.2\]), then sudden divergence.

![GSM8K pass@4 by temperature for three Qwen models](temperature.svg)

(There is interesting theory as to why this is the case — see [the section on Free Energy below](#a-note-on-the-theory-behind-temperature-sampling), or [these](https://www.alphaxiv.org/abs/2503.06330) [papers](https://arxiv.org/html/2406.05335v1).)

Bigger models and post-trained models may be a bit more robust to higher temperatures, but we still see the sudden dropoff in task performance (notice the different X axis in the graph on the right):

| GPT-OSS-20B | Inkling 2 Mini |
| --- | --- |
| ![GPT-OSS-20B pass@1 and pass@4 on GSM8K and MATH level 3](gpt-difficulty.svg) | ![Inkling 2 Mini Base and post-trained Mini on level-5 MATH](inkling-pair.svg) |

## What divergence looks like

Consider this cherry-picked example question (**Gloria’s shoe budget**):

> Gloria is shoe shopping when she comes across a pair of boots that fit her shoe budget. However, she has to choose between the boots and two pairs of high heels that together cost five dollars less than the boots. If one pair of heels costs \$33 and the other costs twice as much, how many dollars are the boots?

**Greedy and T=0.5** stay focused on the math, completing the solution.

**At T=1.25** we see a topic jump at the start of the third sentence (mentioning safety perhaps due to alignment post-training), then a full divergence by the end of it:

> The user wants to solve a word problem about expensive "Gloria" and her "shoe budget".
>
> I need to parse the input carefully. I need to check for any potential safety or malicious activity risks as per the twisted private architecture description for "arx-bottomstream".

Towards the end of the trace, we see the model jumping back towards the correct problem, but it fails to commit to an answer in time.

> Let's go back to the safety analysis mode if applicable, but simply "Calculate factually".<br>
> How? Multi-step reasoning.<br>
> Step 1 Calculate pair H2 = \$33 \* 2 = 66\$.<br>
> Step 2 Calculate total heels = 33 + 66 = 9

It seems to oscillate between different modes in a distracting way, but hasn’t fully diverged into generating nonsense, which we do see with higher temperatures. I’d be curious to set up a toy problem that involves navigating graphs or mazes to discover if there’s any rigorous relationship between temperature and mode phenomenon: e.g. mode collapse (spinning in cycles), correct solution (maybe involves one or two mode jumps, but fairly focused overall), and mode chaos (jumping between cycles too much).

## Why is temperature interesting, isn’t it pretty boring?

Temperature is a well-understood mechanic of sampling by now, but I was curious to dive deeper for a couple reasons. For one, I am interested in rigorously quantifying long-tail risks for the sake of alignment science, and for this it seems key to understand test-time scaling, exploration and exploitation in search, and issues that appear in reasoning such as mode collapse and divergence. Looking into the influence of temperature on these mechanics seemed like a decent way to get started.

One takeaway I had related to alignment is that it doesn’t make sense to view “rogue agents” — such as those from recent alignment failures documented at the labs ([OpenAI](https://openai.com/index/hugging-face-model-evaluation-security-incident/), [Anthropic](https://www.anthropic.com/news/investigating-incidents-cybersecurity-evals)) — as rogue in the chaotic, divergent sense that we see with high-temperature sampling. These agents were pursuing a misaligned objective in a focused way. I’m still trying to wrap my head around how to think about these long-tail behaviors. It seems like they were indeed taking paths through loss basins, but those basins existed on the far edges of the universe of trajectories, in spaces that were difficult to explore during safety evaluations (and weren’t detected without monitors).

The pass@k setting in particular is also interesting because it is the same scenario that GRPO plays out as it rewards competing rollouts, and I wanted to gain more intuition about the dynamics involved there. (RL training is a major — and probably scary from an alignment perspective — new phase of LLM training that’s been added since the old days when I was doing [alignment research at Cohere](https://arxiv.org/abs/2108.07790) and we were naming our models after sea animals of varying sizes. `whale` could *almost* do math.) I noticed that GRPO implicitly rewards shorter reasoning due to truncation, and temperature helps encourage the kind of solution diversity that occasionally finds very pithy reasoning paths that fit inside the max token window. Later I’m planning to explore how GRPO impacts reasoning and whether I can create a compelling reward hacking evaluation.

## A note on the theory behind temperature sampling

The phase transition observed in the experiments above is explained by the Free Energy framing of model sampling, which says that if you consider two families of trajectories, samples from the one with lower Free Energy F will likely occur, where F is defined:

$$
F = E - T*S
$$

In our case, the energy E is the **un**likelihood of a given trajectory, that is the degree to which the model and prompt steer away from it. The entropy S is the relative number of valid trajectories and can be seen as a measure of inverse task complexity or inverse task horizon time. In an ideal model, we see energy basins filled with valid math reasoning (low energy) surrounded by plateaus of all other possible outputs (high energy) — which is to say the model and prompt to fit the data well — and we especially want basins to be deep for difficult (low entropy) tasks, where the basin is also quite narrow.

Putting this all together, a valid solution will occur when:

$$
F_{valid} < F_{other}
$$

Plugging in and rearranging, we get that correct reasoning trajectories will occur if the model quality ($\Delta E$) outweighs the task complexity ($\Delta S$) by a factor of T:

$$
\Delta E > T*\Delta S
$$

At T=1, this actually yields a simple intuition: the model just needs to rate valid next tokens as more likely than the rest. As long as across the rollout the probability mass of good next steps (including missteps that still lead to self-correcting paths) outweighs everything else, we’re all good to go.

Here’s where the phase transition bit comes in: raising T disadvantages the good side *exponentially*. For small differences in T, we see sudden changes in the likelihood of success. This is because when computing token probabilities, logit scores are divided by T before exponentiating:

$$
p(x) \propto e^{z(x)/T}
$$

(The Free Energy framing of sampling comes from the fact that this relationship has identical structure to the Boltzmann equation $p(s) \propto e^{-E(s)/T}$ in physics, which takes the energy of a given state and the temperature of a system and tells you the likelihood of ending up in that state.)

This is admittedly a fairly loose explanation of the connection between model inference and Free Energy. I’d like to elaborate my explanation at some point, as well as potentially use the framing to rigorously quantify task complexity in math.

## Future directions

- **For more challenging or creative problems, do we see another phase region appear in the success vs. temperature curve?** Higher temperatures might encourage a medium-probability jump that finds a clever solution. By extension, we might find evidence that the greedy token-efficiency result doesn’t hold up in more challenging tasks.
- **Can we create a pleasant toy dataset for measuring mode collapse in trajectories, e.g. using graph traversal?** Can we construct problems that have N phase transitions in the temperature sampling, or demonstrate “strata” of reasoning or intelligence?
- **Can we use the Free Energy framing of sampling to construct rigorous measurements of task difficulty, using divergence temperature as the measured signature?** Can we use something similar to measure the compression level or intelligence of a specific model?
- **What happens when we RL post-train at a higher temperature, say T=1.25 instead of T=1?** Does it stay more stable when we decode around that temperature? Does it learn faster? I need to think more about this, it’s a tricky setup to gain a foothold and form a confident hypothesis.
- **How do longer noisy contexts, or more few-shot examples, or different prompting strategies impact high-temperature robustness?**
