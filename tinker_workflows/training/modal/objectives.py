"""Summed objectives over completion positions, aligned with training requests."""

from __future__ import annotations

import torch
from torch import Tensor

from ..rl_loss import RLLossName, TrainingExample
from ..supervised_loss import SupervisedExample


def cross_entropy(current: Tensor, example: SupervisedExample) -> Tensor:
    return -(current * current.new_tensor(example.weights)).sum()


def policy_loss(name: RLLossName, current: Tensor, example: TrainingExample) -> Tensor:
    sampled = current.new_tensor(example.rollout.logprobs)
    advantage = current.new_tensor(example.advantages)
    if sampled.shape != current.shape or advantage.shape != current.shape:
        raise ValueError("Each completion token needs a log probability and an advantage.")
    delta = current - sampled
    if name == "importance_sampling":
        return -(delta.exp() * advantage).sum()
    if name == "dro":
        # Explicit beta from the Tinker DRO example. The service default is unspecified.
        beta = 0.05
        return (0.5 * beta * delta.square() - current * advantage).sum()
    if name == "cispo":
        coefficient = delta.detach().exp().clamp(max=4.0)
        return -(coefficient * current * advantage).sum()
    if name == "ppo":
        ratio = delta.exp()
        clipped = ratio.clamp(0.8, 1.2)
    elif name == "gspo":
        # Share the sequence ratio while retaining each token's own gradient.
        ratio = (delta.detach().mean() + (current - current.detach())).exp()
        clipped = ratio.clamp(1 - 3e-4, 1 + 4e-4)
    else:
        raise ValueError(f"Unsupported Modal loss: {name}")
    return -torch.minimum(ratio * advantage, clipped * advantage).sum()
