# MathMist across languages

We evaluated frozen Qwen3.5-4B on the same first 16 eligible problem IDs in four languages. Each question received four attempts at temperature 1, with seeds 0–3 and a 4,096-token cap. We disabled the English worked example and kept the English boxed-answer instruction constant.

| Question language | pass@1 | pass@2 | pass@4 | Completions at token cap |
| --- | ---: | ---: | ---: | ---: |
| English | 35.9% | 46.9% | 56.2% | 41/64 |
| French | 26.6% | 36.5% | 50.0% | 47/64 |
| Hausa | 42.2% | 57.3% | 68.8% | 37/64 |
| Amharic | 51.6% | 68.8% | 87.5% | 32/64 |

The loader uses the published translation corpus, aligns by example number, and selects questions labeled numerical match with a single integer or decimal English reference. This gives every translation the same gold value. The table measures boxed-answer accuracy under this prompt and token budget. Translation quality, numeral formatting and completion length can all affect the comparison. Sixteen problems provide limited evidence about differences between languages. [MathMist paper](https://aclanthology.org/2026.findings-eacl.131/) · [Pinned translation corpus](https://github.com/mahbubhimel/MathMist/tree/2b82835a9c986217ecec6d87bd04cf163056c03b/Data/Translation%20Data)

```sh
for lang in english french hausa amharic; do
  python -m tinker_workflows.evaluation.evaluate --benchmark mathmist --language "$lang" \
    --model Qwen/Qwen3.5-4B --limit 16 --few-shot off --temperature 1 --seed 0 \
    --max-tokens 4096 --samples-per-question 4 --pass-k 1 2 4 --output "mathmist-$lang.jsonl"
done
```

## Does language accuracy scale at equal prompt length?

![MathMist accuracy versus total model size](matched.svg)

| Question language | Qwen 4B | Qwen 9B | Qwen 35B-A3B | Qwen 397B-A17B |
| --- | ---: | ---: | ---: | ---: |
| English | 2/12 | 3/12 | 2/12 | 4/12 |
| French | 1/12 | 4/12 | 1/12 | 2/12 |
| Hausa | 1/12 | 2/12 | 1/12 | 3/12 |
| Amharic | 3/12 | 4/12 | 1/12 | 4/12 |

These are the same 12 randomly selected numerical MathMist items in each cell, zero-shot at temperature 1 with a 4,096-token generation budget and one attempt. For every model and item, the four fully rendered prompts have **exactly equal server-reported input-token counts**. We prepend repeated spaced periods before the intact question and verify the count on the actual scored call. This controls input length. The padding is visible and varies by language. Equal token counts also leave differences in input content and generated length. The earlier four-language table uses a different item sample and prompting protocol.

The 397B model solved more items than the 4B model in both Hausa and Amharic, but the 35B model solved only one item in each language. Total parameter count alone gives a poor ordering on this pilot. The 35B model activates 3B parameters per token.

Run `python -m tinker_workflows.evaluation.experiments.multilingual.matched matched-results.jsonl` from the repository root. The runner resumes completed model/item groups. Run the adjacent `plot` module with the results file and output figure path to redraw the plot.

Two follow-ups would distinguish language comprehension from prompt effects. Does the language ordering persist when matched translations fit naturally, or when the padding uses a different neutral delimiter? On IDs solved in only one language, does changing the requested *answer* language reverse the result while holding the question language fixed?
