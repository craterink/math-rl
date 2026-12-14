# Reasoning dynamics on MATH-500

GPT-OSS-120B solved **96 of 100** MATH-500 problems under a six-stage Pólya-style scaffold. All 100 responses contained the six headings. In 93 responses, the rendered visible text aligned exactly with the generated token bytes. The embeddings use those 93 complete profiles (90 correct). Seven alignment failures are retained in the measurements. Each point is one solution.

![PCA and t-SNE of stage lengths, with representative examples labeled](trajectory.svg)

We sampled 20 problems per published level with selection seed 2026, then one completion per problem at temperature 1, generation seed 0 and an 8,192-token budget. Each stage counts native tokens whose last byte falls inside its trimmed body. Headings, surrounding whitespace, and the separate reasoning channel are excluded. These are measurements of the **written solution under this scaffold**. A model can plan or verify in several different sections.

| Stage | Read/parse | Retrieve knowledge | Plan | Implement/explore | Verify | Answer |
|---|---:|---:|---:|---:|---:|---:|
| Median body tokens | 60 | 81 | 69 | 147 | 90 | 9 |

PCA and t-SNE use the same six log(1 + count) features standardized across problems. PC1 explains **49.7%** of variance and weights all stages positively, most strongly implementation. PC2 explains **16.1%** and is dominated by answer length (weight +0.90). A symbolic answer can therefore move a point vertically even when the calculation was short. The t-SNE panel shows local neighborhoods (perplexity 20, fixed seed); its orientation and quadrant boundaries have no intrinsic meaning. Three plotted errors give little evidence about which profiles predict errors.

## Examples marked in the figure

Labels run counterclockwise from upper right. Within each quadrant we select the point closest to its 75th percentile on both absolute coordinates, scaled by the axis spread. This favors distinctive examples without picking the most extreme outlier. All eight selected examples passed grading. The six columns give native tokens in stage order.

| Label | MATH-500 index and task | Read | Retrieve | Plan | Implement | Verify | Answer |
|---|---|---:|---:|---:|---:|---:|---:|
| P1 | 481 · Simplify a ratio of products of quartics | 82 | 135 | 109 | 617 | 163 | 17 |
| P2 | 40 · Find an octagon side from an equal-perimeter hexagon | 46 | 49 | 47 | 105 | 58 | 14 |
| P3 | 447 · Count boys given a divisibility constraint | 37 | 95 | 57 | 79 | 60 | 9 |
| P4 | 295 · Find a polygon’s area using roots of a complex quartic | 90 | 147 | 101 | 588 | 100 | 9 |
| t1 | 278 · Convert the largest eight-digit binary integer to decimal | 38 | 71 | 38 | 162 | 72 | 9 |
| t2 | 498 · Evaluate a power in a rational recurrence | 55 | 150 | 76 | 316 | 176 | 9 |
| t3 | 308 · Find surface area after slicing a regular tetrahedron | 80 | 145 | 112 | 731 | 114 | 17 |
| t4 | 235 · Combine three recurring decimals as a fraction | 52 | 47 | 39 | 98 | 105 | 13 |

The quartic product and complex polygon both took about 600 implementation tokens. Their final answers help explain their split across PC2: the product gives a polynomial in n, while the polygon question asks for the integer 11.

[Pinned MATH-500 dataset](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be)

From the repo root, run the sampler with the evaluator dependencies and `TINKER_API_KEY`. To redraw from saved measurements, only the plotting dependencies are needed.

```sh
python -m tinker_workflows.evaluation.experiments.task_difficulty.reasoning_dynamics.run local-results.jsonl
python -m pip install scikit-learn==1.7.2 matplotlib==3.10.8
dir=tinker_workflows/evaluation/experiments/task_difficulty/reasoning_dynamics
python "$dir/plot.py" local-results.jsonl trajectory.svg
```
