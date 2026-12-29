# Exploring math difficulty with black-box methods

Code is included for the main results only (those not in toggles).

- [Basic difficulty sweep](basic_difficulty_sweep/run.py) and [N-token answer probing](forced_answer.py)
- [Reference selection](compute_matching/references.py), [pilot](compute_matching/pilot.py) and [calibration](compute_matching/calibrate.py)
- [Problem extensions](compute_matching/extensions.py), [study](compute_matching/run.py) and [instructions for reproducing the comparison](compute_matching/EXPERIMENTS.md)

## Math difficulty and reasoning length

I was curious what makes solving some math problems more difficult for reasoning models than others. Intuitively, I found that reasoning length, per-token surprisal, and instant-prediction\* error rate all correlate with MATH difficulty levels (L1-L5; labels come from the AoPS [rating standards](https://artofproblemsolving.com/wiki/index.php/AoPS_Wiki:Competition_ratings)). I also included problems from the AIME and HMMT datasets as two additional levels of difficulty.

\*If N-token prediction is the process of interrupting reasoning at token N then demanding a final answer, instant prediction is just 0-token prediction

![Generated tokens to the first correct answer by difficulty](basic_difficulty_sweep/first_correct_token.png)

![Mean surprisal in bits per completion token](basic_difficulty_sweep/mean_surprisal.png)

![Inkling 2 Mini accuracy with full reasoning, 128 reasoning tokens or an instant prediction](basic_difficulty_sweep/answer_accuracy_128.png)

<details>
<summary>Replication across models</summary>

<i>Note 1: </i>These results are from Inkling 2 Mini, but they replicate across other models (as do the other results in this writeup):

![Reasoning length, surprisal and accuracy for Inkling, Nemotron, GPT-OSS and GLM](basic_difficulty_sweep/comparison.png)

![The same measures for Inkling, GLM and Kimi models](basic_difficulty_sweep/large.png)

</details>

<details>
<summary>Memorization, reasoning budgets and problem edits</summary>

<i>Note 2: </i>There are possible memorization confounds with the instant-prediction setup due to [training data contamination](https://arxiv.org/html/2405.00332v1) (it’s possible that easier problem statements are just easier to memorize), so I double-checked a couple similar setups and found that the trend holds:

(1) The trend holds across a sweep of reasoning budget — more reasoning budget is required to predict the answer to harder problems:

![N-token prediction accuracy through 1,024 reasoning tokens](inkling_difficulty/interrupt_answer/forced_answer_accuracy.png)

HMMT having nonzero instant-prediction accuracy seems to be a sign of memorization, especially since it drops at 128 tokens. AIME and HMMT see similar performance in this budget range, but if you extend the sweep you see that AIME performance begins to creep consistently above HMMT:

![AIME and HMMT prediction accuracy through 16,384 reasoning tokens](figures/contest_predictions.png)

And (2) the trend also holds when different perturbations are added to the problems:

![Instant prediction accuracy on 113 problem families under three edits](figures/problem_edits.png)

</details>

Just like next token predictions in an L1 trace, these results are not so surprising. Harder tasks, on average, require longer solutions and thus have a final answer that’s difficult to compute in a limited number of forward passes. The instant prediction results clearly have confounds with reasoning length, but for mean surprisal that relationship is not as clear: next I wanted to tease out what’s happening with mean surprisal, so I constructed an artificial dataset of long-but-easy problems.

## Mean surprisal is a possible measure of problem difficulty?

If we compare easy problems requiring long, multi-step solutions to hard problems with solutions of matching length, there’s an interesting trend: N-token prediction can be better on the harder problems while per-token surprisal remains high, implying models can be more confident generating the easier solution even if it takes many steps of active computation to work out the final answer.

We investigated three “long-but-easy” setups:

1. **L1 + K** Extend L1 problems with K easy steps of the form: “Take the answer and add 3. Now multiply by 2. Now subtract 7….”, using a random synthetic generator.

   Example L1 + 3:

   > For what value of $x$ is $2^3 \cdot 3^x = 72$?<br />Use the result as a starting score. Apply these updates in order: add 5, add 13, multiply by 2. What is the final score?

2. **L1 \* K** Combine K different L1 problems, asking for the sum of their numerical answers.

   Example L1 \* 3:

   > Solve each of the following independent math problems.
   >
   > 1. For what value of $x$ is $2^3 \cdot 3^x = 72$?
   > 2. What is the remainder when $1+2+\dots+10$ is divided by 9?
   > 3. $441+2(21)(19)+361=x$. Solve for $x$.<br />Return the sum of their numerical answers.

3. **GSM8K \* K** Combine K different GSM8K problems with integer answers and ask for the sum of their numerical answers.

   Example GSM8K \* 3:

   > A financial worksheet contains three independent scenarios.
   >
   > 1. Ronnie received \$5, and Rissa received three times as much. Both give their sister an equal amount. Rissa has four-fifths of her money left. How much does Ronnie have left?
   > 2. John buys two pairs of shoes for each of his three children at \$60 per pair. How much did he pay?
   > 3. Janet spends \$3.50 on ice cream, \$15 on movie tickets and \$8.50 on a bracelet. She started with \$40. How much does she have left?<br />Return the sum of the requested dollar amounts.

Mean surprisal generally stayed around or below the original problem’s level, and generally remained below length-matched harder problems:

![Reasoning length and per-token surprisal for original and extended problems](compute_matching/reasoning_surprisal.png)

*Each dot represents one problem. Diamonds and numbers show group medians.*

Interestingly, I found that solutions to L5 problems are predictable earlier in a reasoning trace than solutions to L1 \* K problems of similar reasoning length, which suggests that instant-prediction performance may tell you more about computation requirements than about problem difficulty.

![N-token prediction accuracy for all three extensions, their original questions and MATH L5](compute_matching/prediction_accuracy.png)

<details>
<summary>Which sentences are surprising?</summary>

<i>Aside — qualitative investigation: </i>When you look at which sentences in solutions are high-surprisal, you see that interpretation, planning, and second-guessing/verification sentences seem to rank above others, with computation-focused sentences ranking quite low.

For example, sentences with = signs have consistently low surprisal:

![Mean per-token surprisal by sentence ending and presence of an equals sign](figures/sentence_surprisal.png)

This is reinforced by a quick experiment checking surprisal when the solution facts + plans are already spelled out for the model:

![Surprisal with facts, a plan, both or neither supplied](figures/facts_and_plans.png)

</details>

By constructing artificial long-but-easy problems, we saw that the reasoning length and instant-answer prediction metrics (which we found above to <i>correlate</i> with math problem difficulty) are actually proxies for something more mundane, something like computation required by the problem.

Mean surprisal may be a better measure of the difficulty involved in each step of the solution, but this needs more investigation: for example, considering how interpretation and verification sentences like ““Let's not assume divide by a unless establish nonzero” are high-surprisal, it may be more a symptom of difficult solutions than a measure of intelligent reasoning.

<details>
<summary>Surprisal across models</summary>

(Moreover, it is unclear how this metric holds up across different models — e.g., it doesn’t necessarily trend down as models’ task performance goes up)

![Per-token surprisal versus 128-token L5 prediction accuracy across seven models](figures/model_surprisal.png)

How is this possible? Kimi K3.1, for instance, has shorter reasoning traces on average, so it might be compressing more difficult solutions into shorter, higher-surprisal traces.

</details>

## Different types of difficulty

These results made me hypothesize that there are different types of task difficulty:

- Computation intensive: Models need to do lots of sequential calculations
- Knowledge intensive: Models need to recall specific formulas or make insights
- Low signal-to-noise ratio: Models need to be robust to noise in the input
- <i>(There’s also probably a dimension around working memory usage, but I need to think more about this.)</i>

We looked a bit at computation-intensive tasks already — and it’s easy to imagine how to investigate how robustness and task difficulty relate — but I would like to explore how to identify knowledge-intensive tasks in later writeups. I’m particularly curious whether there’s a difference between knowledge and insight, i.e. recalling facts vs. making a clever connection between multiple facts — this might be measured by checking where parallel samples recover more solutions:

| Bottleneck | More thinking tokens | More parallel samples | Bigger model |
| --- | --- | --- | --- |
| Compute | Strong | Weak | Moderate |
| Knowledge | Moderate | Weak | Strong |
| Insight | Moderate | Strong | Strong |

<i>Table 1: </i>The strength descriptors in the table indicate which interventions are likely to solve each bottleneck type. For example, for compute-intensive problems, more thinking tokens is most likely to lead to improvements. The hypothesized behavioral difference between knowledge- and insight-intensive problems is that more parallel samples would not be likely to recover solutions in knowledge bottlenecks, whereas it would be in insight bottlenecks. In comparison, thinking tokens have been [seen](https://arxiv.org/abs/2603.09906) to help knowledge recall, and might similarly help with insight.

I also have a sketchier hypothesis: the entropy of reasoning trajectories is relatively constant as intelligence increases — i.e. logical reasoning only supports a certain subset of continuations given a set of facts, and thus only requires a certain level of model quality —  but that smarter models can bring in more facts and make bigger leaps of insight. I’d love to try to disentangle these types of intelligence formally and connect them to the theoretical [free-energy model of inference](../decoding/README.md#a-note-on-the-theory-behind-temperature-sampling). I wonder if reasoning training is just [pulling out a Logical Persona](https://arxiv.org/abs/2510.07364), reinforcing a mode with an inherent entropy floor that only requires so many bits to represent in any model.

If this is true, then I wonder if prior work finding correlations between a particular metric (such as [last-layer activation energy](https://arxiv.org/abs/2603.03415)) and task difficulty is indirectly measuring knowledge traversal rather than some fundamental reasoning power, or is picking up on reasoning length confounds (as [thought anchors](https://arxiv.org/abs/2506.19143) might be with long-range attention). But I am just getting to know this space; for instance, I haven’t looked into white-box measures yet at all (though I am hoping to soon), and I’m just gesturing at what might be an interesting future direction for me to explore.

<details>
<summary>Temperature divergence after matching reasoning length</summary>

<i>Aside: </i>For another example of the reasoning length confounds, I was curious whether harder problems would be more susceptible to [temperature divergence](../decoding/README.md#phase-transitions) than easier problems — I found that this was not the case once we control for reasoning length.

![Script drift or repetition before and after reasoning length matching](figures/temperature.png)

</details>

## Why is this interesting for AI alignment? Isn’t interpretability a bit of a rabbit hole?

My takeaways from this experimentation are:

- Task difficulty is a complicated thing to compare, and especially hard to quantify
- [Interpretability is difficult](https://aifrontiersmedia.substack.com/p/the-misguided-quest-for-mechanistic?utm_source=bluedot-impact), with lots of confounds and possible interpretations for each result
- It’s possible that logical reasoning only requires a threshold amount of intelligence, with smarter models adding extra knowledge, better insight, and more robustness to noise

While these results do not directly shed light on important questions in alignment, they inform my approach as I begin looking specifically at misalignment. I am now less confident that pursuing some mathematical framework for how misalignment emerges is the right direction — especially considering the inherent [ambiguity of alignment](https://openai.com/index/surprising-agent-behavior-in-eim1/#1-the-ambiguity-of-alignment). It seems plausible that any emergent misalignment that is straightforward to quantify is simply not an interesting case of misalignment that you’d see in deployment. AI behavior that can be reduced to symbols (and hence mathematized) will always fall short of the full spectrum of interesting behavior. Instead, it might be more impactful to measure a new misaligned behavior, or to argue about how [meta-framing](https://openai.com/index/surprising-agent-behavior-in-eim1/#3-implications-for-our-treatment-of-future-incidents) of alignment research will impact alignment with some demonstrative experiments.

There is a chance that continuing to explore the nature of task difficulty would yield some results for scalable oversight. For example, if we can isolate reasoning and knowledge recall in the model architecture, maybe this would help us verify reasoning traces. Another possible application is in distinguishing inability from strategic underperformance. If a smart model is sandbagging on a task, performance might be significantly more volatile with respect to changes in incentive structure and situational setup. On the other hand, math is a verifiable domain, whereas most questions of alignment occur outside the realm of verifiability, in the realm of values. Was it [aligned](https://openai.com/index/surprising-agent-behavior-in-eim1/#1-to-what-extent-did-the-agents-pursue-seemingly-unrelated-goals) for OAI agents to train a daughter? It depends to what degree creative exploration might yield new task insights, as well as the agents’ “underlying intentions”.  But these aspects are hardly quantifiable in general, and so it seems plausible that any results that apply to scalable oversight or sandbagging in strictly verifiable domains are unlikely to be broadly impactful.
