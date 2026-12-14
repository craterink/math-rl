# How does LoRA capacity affect math reasoning?

We vary rank **4 → 16 → 64** with all targets enabled. At rank 16 we also train **MLP only**, **attention only** and **unembedding only**. All six arms use the same shuffled level-5 MATH questions, with 64 held out. Each of 30 batches samples eight answers per problem on eight problems. The frozen model first tries four draws per training candidate at 2,048 tokens. We keep questions with one to three successes and reuse the same selection across arms.

- Do larger ranks take longer per update and eventually reach lower held-out error? Time includes the forward, backward and optimizer calls, including service latency. Only groups with mixed rewards train, so compare trained token counts too.
- Does MLP-only training help most on short problems and lose ground on long ones? Split the validation set in half by input token count before comparing final mistakes. Track capped answers separately.

Run from the repository root with the [training environment](../../README.md).

```sh
python -m tinker_workflows.training.experiments.lora.run tinker_workflows/training/runs/lora
python -m tinker_workflows.training.experiments.lora.summarize tinker_workflows/training/runs/lora
```

Every five batches we grade a single 4,096-token draw at both 2,048 and 4,096 tokens, using the last visible box in each prefix. A correct early answer can be revised later. The paired change in tokens to the first correct visible box uses questions with a correct box both before and after training. Negative values mean earlier answers. Read the paired count alongside error and truncation rates.

Run one sweep per directory. The screen is shared across arms and runs sequentially. A batch with no within-group reward differences skips the optimizer update.
