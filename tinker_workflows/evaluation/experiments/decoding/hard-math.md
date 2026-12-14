# Do different temperatures unlock different MATH-500 problems?

![Qwen3.5-4B fresh-seed comparison on selected MATH-500 items](hard-math.svg)

**At three attempts per temperature, 0.1 and 0.7 solved exactly the same 12 of 18 problems.** Temperatures 0.9 and 1.1 solved subsets of those questions (10 and 8). Allocating one attempt each to 0.1, 0.7 and 1.1 averaged 11.7 solved problems across the six assignments of those temperatures to the three seeds.

We sampled six test problems per published level (3, 4 and 5; selection seed 821) before drawing any completions. Frozen Qwen3.5-4B used the standard worked example, last-visible-box grading, an 8,192-token cap and seeds 0–2 per temperature. Level 5 was viable in this sample: four of six problems had at least one correct answer. Across the screen, 107 attempts delivered correct boxes; all 109 remaining attempts hit the cap without a gradable box.

**Which differences repeated?** We ranked items by the difference in per-attempt success between the equally weighted 0.7–1.1 range and 0.1, then took two from each end (ties broken by index). For each item we ran 12 fresh attempts at 0.1 and 12 using the warmer range, four at each setting, on paired seeds 100–111.

- **Distance between parallel lines (#288, level 5):** 9/12 correct at 0.1 versus 3/12 in the warmer range. Cap hits rose from 3 to 9.
- **Count integers whose cube divides 10! (#197, level 5):** 5/12 versus 1/12. Cap hits rose from 7 to 11.
- **Median of an isosceles triangle (#192, level 3):** the strongest initial warmer candidate finished 10/12 versus 11/12 on fresh attempts. **Class average (#471, level 3)** was tied at 12/12.

The clearest replicated difference was whether the answer arrived within budget. We found no convincing warmer-only unlock or evidence here that mathematical creativity explained the temperature effect. Our three-attempt coverage test addresses a finite sampling budget. The broader study of temperature diversity tested much larger budgets. [On the Role of Temperature Sampling in Test-Time Scaling](https://arxiv.org/abs/2510.02611)
