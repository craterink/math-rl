"""Render prompts and grade rollouts from an open policy."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean
from typing import Any, cast

from transformers import PreTrainedTokenizerBase

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.metrics import EvaluationMetric, MetricSummary, summarize_metrics
from tinker_workflows.evaluation.observations import ResponseObservation
from tinker_workflows.evaluation.rendering import Message, MessageRenderer

from .backend import PolicyRef, PolicySampler, Rollout, SamplingParams


def encode_chat(
    tokenizer: PreTrainedTokenizerBase, messages: list[Message], *, add_generation_prompt: bool,
    **chat_template_kwargs: Any,
) -> list[int]:
    # Transformers' annotations don't distinguish a single un-tokenized conversation.
    conversation = cast(list[dict[str, str]], messages)
    text = cast(str, tokenizer.apply_chat_template(
        conversation, tokenize=False, add_generation_prompt=add_generation_prompt, **chat_template_kwargs,
    ))
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass(frozen=True)
class RolloutGroup:
    problem: Problem
    prompt: list[int]
    completions: tuple[Rollout, ...]


@dataclass(frozen=True)
class PolicyEvaluator:
    renderer: MessageRenderer
    tokenizer: PreTrainedTokenizerBase
    decode: Callable[[list[int]], str]
    chat_template_kwargs: Mapping[str, object] = field(default_factory=dict)

    @property
    def stop_tokens(self) -> tuple[int, ...]:
        eos = self.tokenizer.eos_token_id
        if isinstance(eos, int):
            return (eos,)
        if isinstance(eos, list):
            return tuple(token for token in eos if isinstance(token, int))
        return ()

    def encode_messages(self, messages: list[Message], *, add_generation_prompt: bool) -> list[int]:
        return encode_chat(
            self.tokenizer, messages, add_generation_prompt=add_generation_prompt, **self.chat_template_kwargs,
        )

    def prompt(self, problem: Problem) -> list[int]:
        return self.encode_messages(self.renderer.render(problem), add_generation_prompt=True)

    async def sample_groups(
        self, sampler: PolicySampler, policy: PolicyRef, problems: Sequence[Problem],
        count: int, parameters: SamplingParams,
    ) -> list[RolloutGroup]:
        prompts = [self.prompt(problem) for problem in problems]
        groups = await sampler.sample(policy, prompts, count=count, parameters=parameters)
        return [
            RolloutGroup(problem, prompt, group)
            for problem, prompt, group in zip(problems, prompts, groups, strict=True)
        ]

    def observe(self, problem: Problem, rollout: Rollout) -> ResponseObservation:
        response = self.decode(rollout.tokens)
        answer, correct = self.renderer.grade(problem, response)
        return ResponseObservation(problem, response, answer, correct, len(rollout.tokens), rollout.stop_reason)

    def correct(self, problem: Problem, rollout: Rollout) -> bool:
        return self.observe(problem, rollout).correct

    def summarize(self, groups: Sequence[RolloutGroup], metrics: Sequence[EvaluationMetric],
                  ) -> dict[str, MetricSummary]:
        """Compute named metrics from already sampled rollouts."""
        return summarize_metrics(
            (self.observe(group.problem, rollout) for group in groups for rollout in group.completions),
            metrics,
        )

    async def evaluate(
        self, sampler: PolicySampler, policy: PolicyRef, problems: Sequence[Problem], parameters: SamplingParams,
    ) -> tuple[tuple[RolloutGroup, ...], float]:
        groups = tuple(await self.sample_groups(sampler, policy, problems, 1, parameters))
        accuracy = fmean(self.correct(group.problem, group.completions[0]) for group in groups)
        return groups, accuracy
