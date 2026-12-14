# Does harder math break down at lower temperatures?

![Accuracy, missing boxes and cap rates by level](difficulty.svg)

Qwen3.5-9B answered 16 seeded random MATH-500 questions at each of levels 1, 3 and 5. Each temperature used the same questions, one attempt per question, the same worked example and a 4,096-token output cap. At temperature 1 the model solved 13, 9 and 5 questions respectively. By 1.4 it solved 2, 1 and 1; by 1.5 every attempt lacked a final box. Level 5 already hit the cap on 11/16 attempts at temperature 1. The harder set starts lower, and this pilot cannot resolve a separate onset temperature for incoherent reasoning. Missing boxes measure grading failure, which can also arise from a coherent but unfinished solution.

## How concentrated are the next-token probabilities?

![Entropy, nucleus size, frequency of multiple plausible tokens and contributing questions](probabilities.svg)

A separate T = 1 run returned the top 20 probabilities at each generated position. Entropy is in bits, with all remaining mass pooled into one outcome, giving a lower bound. The 20% nucleus size counts the fewest ranked tokens whose probabilities sum to at least 0.2. The returned top 20 sufficed at every position. Generation used the full sampling distribution.

At the first generated position, median entropy was **1.05, 1.35 and 1.45 bits** for levels 1, 3 and 5. Across the first 100 tokens the medians were **0.002, 0.001 and 0.002 bits**. The ordering at the first position disappears across that opening window. Median nucleus size stayed at one throughout; the third panel shows how often a second token was needed.

Each 100-token bucket gets one median per problem, then a median across problems. The third panel averages within-problem fractions. Only completed buckets contribute. By tokens 2,901–3,000 the level 1, 3 and 5 curves represent 4, 9 and 13 problems respectively, which limits comparisons late in generation.
