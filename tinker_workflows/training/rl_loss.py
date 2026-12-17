"""Tinker loss selection and packing for a sampled completion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, cast

import tinker

from tinker_workflows.utils import validate_inputs

Loss = Literal["importance_sampling", "ppo", "cispo", "dro", "gspo", "stable_reinforce"]


class RLLoss(Protocol):
    """Describe a Tinker loss and the training input it consumes."""

    @property
    def name(self) -> Loss: ...

    @property
    def requires_rollout_provenance(self) -> bool: ...

    def pack_training_datum(
        self, prompt: list[int], rollout: tinker.SampledSequence, advantages: Sequence[float],
    ) -> tinker.Datum: ...


def _validate_rollout_provenance(
    self: TinkerRLLoss, prompt: list[int], rollout: tinker.SampledSequence, advantages: Sequence[float],
) -> None:
    if self.requires_rollout_provenance and not rollout.sequence_id:
        raise ValueError("The selected loss requires recorded rollout provenance.")


@dataclass(frozen=True)
class TinkerRLLoss:
    """Pack token targets and per-token advantages for a built-in Tinker RL loss."""

    name: Loss

    @property
    def requires_rollout_provenance(self) -> bool:
        return self.name == "stable_reinforce"

    @validate_inputs(_validate_rollout_provenance)
    def pack_training_datum(
        self, prompt: list[int], rollout: tinker.SampledSequence, advantages: Sequence[float],
    ) -> tinker.Datum:
        # Example with three prompt tokens (P) and two sampled tokens (S).
        # Each column pairs an input token with the next token it predicts.
        #
        # Position       0       1       2       3
        # model_input    P0      P1      P2      S0
        # target_tokens  P1      P2      S0      S1
        # logprobs      0.0     0.0    logp0   logp1
        # advantages    0.0     0.0     adv0    adv1
        #
        # The first P token has no target position. The last P token predicts
        # the first S token, so only len(prompt) - 1 loss positions get zeros.
        # Prompt logprobs are placeholders and prompt advantages give no
        # direct RL credit. Sampled logprobs come from the rollout, and
        # sampled advantages come from the RL strategy.
        tokens = prompt + rollout.tokens
        prefix = len(prompt) - 1
        datum = tinker.Datum(
            model_input=tinker.ModelInput.from_ints(tokens[:-1]),
            loss_fn_inputs={
                "target_tokens": tokens[1:],
                "logprobs": [0.0] * prefix + rollout.logprobs,
                "advantages": [0.0] * prefix + list(advantages),
            },
        )
        if not self.requires_rollout_provenance:
            return datum
        sequence_id = cast(str, rollout.sequence_id)  # Checked before building the datum.
        # Each span refers to the same recorded sequence. Its offset is
        # relative to either that sequence's prompt or its sampled completion.
        # In the example, P(offset, length) and S(offset, length) tile the rows.
        #
        # model_input   [ P0  P1  P2 ][ S0     ]  P(0, 3), S(0, 1)
        # loss targets  [ P1  P2     ][ S0  S1 ]  P(1, 2), S(0, 2)
        #
        # A one-token completion has no sampled input span, and a one-token
        # prompt has no prompt target span. Omit those empty spans.
        prompt_span = tinker.PromptProvenanceSpan
        sample_span = tinker.SampledProvenanceSpan
        model_spans = [prompt_span(sequence_id=sequence_id, offset=0, length=len(prompt))]
        if len(rollout.tokens) > 1:
            model_spans.append(sample_span(sequence_id=sequence_id, offset=0, length=len(rollout.tokens) - 1))
        loss_spans = [sample_span(sequence_id=sequence_id, offset=0, length=len(rollout.tokens))]
        if prefix:
            loss_spans.insert(0, prompt_span(sequence_id=sequence_id, offset=1, length=prefix))
        return datum.with_provenance(model_input=model_spans, loss_fn_inputs=loss_spans)
