# What do Adam's moments do to LoRA updates?

![Norms, directions and training success across Adam settings](adam.svg)

We train a rank-4 LoRA policy with two trainable factors on modular addition and multiplication. It samples eight answers per question and uses group-centered binary rewards. The frozen policy features distinguish individual questions. This setup measures optimizer dynamics on a fixed training table. Dotted lines mark switches in the more frequent operation.

The first three rows replay the same 160 gradients of one LoRA factor from the reference training run. Every cell changes one Adam parameter from the reference `(0.9, 0.95, 0.03)`. The last row runs each setting on-policy and shows the mean probability of the correct answer across the training table. Curves show trailing nine-step medians. The local learning rate is specific to this small experiment.

- **β₁ remembers the signed gradient.** At 0, 0.9 and 0.98, the median Frobenius step norm fell from 0.139 to 0.048 to 0.044. Successive updates became more aligned (median cosine 0.139, 0.972 and 0.997), while alignment with the current negative gradient fell (0.959, 0.503 and 0.247). Averaging the gradient vector changes both magnitude and direction.
- **β₂ remembers squared gradients coordinate by coordinate.** At 0.5, 0.95 and 0.999, successive-update cosine was 0.952, 0.972 and 0.973. The largest absolute coordinate step was 1.103, 0.030 and 0.034 respectively. At low β₂ the denominator can decay faster than the first moment after a gradient spike, amplifying an old direction.
- **Learning rate scales the preconditioned update.** On the fixed stream, 0.25× and 4× the learning rate scaled every step by exactly those factors and preserved direction. The 1.103 coordinate step at a learning rate of 0.03 illustrates why learning rate alone cannot impose a step-norm or policy-KL bound. Directions can change in the live run as the policy changes which trajectories it samples.

Run with NumPy and Matplotlib from the repository root.

```sh
python -m tinker_workflows.training.experiments.adam.run adam.svg
```

The command prints both the largest matrix norm and the largest coordinate update. The gradients come from local rollouts. In the pinned Tinker SDK, `forward_backward` returns per-datum loss outputs and scalar metrics. Consecutive full-precision adapter exports would yield weight updates by subtraction, while raw gradient access would require separate support.
