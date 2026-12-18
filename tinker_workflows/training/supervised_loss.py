"""Pack weighted next-token targets for supervised fine-tuning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np
import tinker

SupervisedLossName = Literal["cross_entropy"]


@dataclass(frozen=True)
class SupervisedExample:
    prompt: tuple[int, ...]
    completion: tuple[int, ...]
    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.prompt or not self.completion:
            raise ValueError("A supervised example needs a prompt and a target completion.")
        if len(self.weights) != len(self.completion) or any(
            not isfinite(weight) or weight < 0 for weight in self.weights
        ) or not any(self.weights):
            raise ValueError("Supply nonnegative finite weights with positive total weight for each completion.")


@dataclass(frozen=True)
class SupervisedUpdate:
    loss: SupervisedLossName
    examples: Sequence[SupervisedExample]

    @property
    def loss_weight(self) -> float:
        return sum(sum(example.weights) for example in self.examples)


@dataclass(frozen=True)
class TinkerSupervisedLoss:
    """Select weighted cross-entropy and pack its completion targets."""

    name: SupervisedLossName

    def pack_training_datum(self, example: SupervisedExample) -> tinker.Datum:
        tokens = example.prompt + example.completion
        return tinker.Datum(
            model_input=tinker.ModelInput.from_ints(list(tokens[:-1])),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
                "weights": tinker.TensorData.from_numpy(
                    np.asarray([0.0] * (len(example.prompt) - 1) + list(example.weights), dtype=np.float32),
                ),
            },
        )
