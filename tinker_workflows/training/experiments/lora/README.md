# How does LoRA capacity affect math reasoning?

We vary rank **4 → 16 → 64** with all targets enabled. At rank 16 we also train **MLP only**, **attention only** and **unembedding only**. All six arms use the same shuffled level-5 MATH questions, with 12 held out. Each batch samples four answers on each of three problems.

- Do larger ranks take longer per update and eventually reach lower held-out error? Time includes the forward, backward and optimizer calls, including service latency. Only groups with mixed rewards train, so compare trained token counts too.
- Does MLP-only training help most on short problems and lose ground on long ones? Split the validation set in half by input token count before comparing final mistakes. Track capped answers separately.

Run from the repository root with the [training environment](../../README.md).

```sh
python -m tinker_workflows.training.experiments.lora.run tinker_workflows/training/runs/lora
python -m tinker_workflows.training.experiments.lora.summarize tinker_workflows/training/runs/lora
```

The three-batch pilot measures feasibility and early movement. To assess convergence, increase `--steps` and repeat with different seeds in separate directories. The held-out loss is the fraction of incorrect final answers. Sampling is stochastic even with matched question order.
