# Modal sampling

Install the [workflow requirements](../../evaluation/requirements.txt) and
`modal==1.7.0` locally with Python 3.12. Authenticate with `modal setup`.
The shared sampling types import the Tinker SDK. No Tinker API key is required.
Torch and PEFT are installed in the worker image.

## Evaluation

The CLI defaults to Tinker. Selecting Modal starts a billable ephemeral app
with one L40S for the duration of evaluation.

```sh
python -m tinker_workflows.evaluation.evaluate --backend modal \
  --model Qwen/Qwen2.5-0.5B-Instruct --benchmark gsm8k --limit 4 \
  --samples-per-question 2 --pass-k 1 2 --output modal.jsonl
```

Use a public Hugging Face causal model that fits on one GPU. Base models
require no volume. To sample an existing PEFT adapter, replace `--model ID`
with `--checkpoint modal://math-rl-adapters/RUN/NAME`. The worker mounts
the existing volume read-only and uses the adapter's base model for tokenization.

## Fixed-policy sampling

```python
from tinker_workflows.training.backend import SamplingParams
from tinker_workflows.training.modal.backend import ModalManagedBackend

managed = ModalManagedBackend.sampling(base_model="Qwen/Qwen2.5-0.5B-Instruct")
async with managed.open() as sampler:
    groups = await sampler.sample(
        sampler.policy, prompts, count=4, parameters=SamplingParams(128, 0.7, seed=1),
    )
```

Each prompt is a list of token IDs. Groups follow prompt order. Set
`concurrency` to cap the simultaneous draws in each GPU batch or `gpu` to
choose another GPU. The sampler also works with `PolicyEvaluator.sample_groups`.
Chat templates and reasoning extraction can differ across providers.

## Verification

For local model tests install `torch==2.9.1` and `peft==0.18.1` alongside
the local requirements. Run `python -m unittest discover -s tests`.
This optional smoke test starts a billable GPU and samples a small public
model without writing a checkpoint.

```sh
MATH_RL_LIVE_MODAL=1 python -m unittest discover -s tests -p test_modal_live.py
```
