"""Tinker loss selection and packing for a sampled completion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast

import numpy as np
import tinker

from tinker_workflows.utils import validate

if TYPE_CHECKING:
    from tinker_workflows.training.backend import Rollout

RLLossName = Literal["importance_sampling", "ppo", "cispo", "dro", "gspo", "stable_reinforce"]


def requires_rollout_provenance(loss: RLLossName) -> bool:
    return loss == "stable_reinforce"


@dataclass(frozen=True)
class TrainingExample:
    prompt: list[int]
    rollout: Rollout
    advantages: Sequence[float]


@dataclass(frozen=True)
class RLUpdate:
    loss: RLLossName
    examples: Sequence[TrainingExample]

    @property
    def loss_weight(self) -> int:
        return sum(len(example.rollout.tokens) for example in self.examples)


class RLLoss(Protocol):
    """Describe a Tinker loss and the training input it consumes."""

    @property
    def name(self) -> RLLossName: ...

    @property
    def requires_rollout_provenance(self) -> bool: ...

    def pack_training_datum(
        self, prompt: list[int], rollout: Rollout, advantages: Sequence[float],
    ) -> tinker.Datum: ...


def _validate_rollout_provenance(
    self: TinkerRLLoss, prompt: list[int], rollout: Rollout, advantages: Sequence[float],
) -> None:
    if self.requires_rollout_provenance and not rollout.sequence_id:
        raise ValueError("The selected loss requires recorded rollout provenance.")


@dataclass(frozen=True)
class TinkerRLLoss:
    """Pack token targets and per-token advantages for a built-in Tinker RL loss."""

    name: RLLossName

    @property
    def requires_rollout_provenance(self) -> bool:
        return requires_rollout_provenance(self.name)

    @validate(_validate_rollout_provenance)
    def pack_training_datum(
        self, prompt: list[int], rollout: Rollout, advantages: Sequence[float],
    ) -> tinker.Datum:
        # Example with three prompt tokens (P) and two sampled tokens (S).
        # Each column pairs an input token with the next token it predicts.
        #
        # Position       0       1       2       3
        # model_input    P0      P1      P2      S0
        # target_tokens  P1      P2      S0      S1
        # logprobs      0.0     0.0    logp0   logp1
        # advantages    0.0     0.0     adv0    adv1
        tokens = prompt + rollout.tokens
        prefix = len(prompt) - 1
        datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": tinker.TensorData.from_numpy(np.asarray(tokens[1:], dtype=np.int64)),
                "logprobs": tinker.TensorData.from_numpy(
                    np.asarray([0.0] * prefix + rollout.logprobs, dtype=np.float32),
                ),
                "advantages": tinker.TensorData.from_numpy(
                    np.asarray([0.0] * prefix + list(advantages), dtype=np.float32),
                ),
            },
        )
        if not self.requires_rollout_provenance:
            return datum
        sequence_id = cast(str, rollout.sequence_id)  # Checked before building the datum.
        # We need to tell Tinker where exactly each token came from in the
        # prompt or the completion.
        #
        # model_input   [ P0  P1  P2 ][ S0     ]  P(0, 3), S(0, 1)
        # loss targets  [ P1  P2     ][ S0  S1 ]  P(1, 2), S(0, 2)
        prompt_span = tinker.PromptProvenanceSpan
        sample_span = tinker.SampledProvenanceSpan
        model_spans: list[tinker.PromptProvenanceSpan | tinker.SampledProvenanceSpan] = [
            prompt_span(sequence_id=sequence_id, offset=0, length=len(prompt)),
        ]
        if len(rollout.tokens) > 1:
            model_spans.append(sample_span(sequence_id=sequence_id, offset=0, length=len(rollout.tokens) - 1))
        loss_spans: list[tinker.PromptProvenanceSpan | tinker.SampledProvenanceSpan] = [
            sample_span(sequence_id=sequence_id, offset=0, length=len(rollout.tokens)),
        ]
        if prefix:
            loss_spans.insert(0, prompt_span(sequence_id=sequence_id, offset=1, length=prefix))
        return datum.with_provenance(model_input=model_spans, loss_fn_inputs=loss_spans)
