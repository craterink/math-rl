"""Render prompts and grade rollouts from an open policy."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from statistics import fmean
from typing import Any, cast

from transformers import PreTrainedTokenizerBase

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.observations import ObservationMeasurement, ResponseObservation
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

    def encode_messages(
        self, messages: list[Message], *, add_generation_prompt: bool, continue_final_message: bool = False,
    ) -> list[int]:
        return encode_chat(
            self.tokenizer, messages, add_generation_prompt=add_generation_prompt,
            continue_final_message=continue_final_message, **self.chat_template_kwargs,
        )

    def prompt(self, problem: Problem, *, assistant_prefix: str = "") -> list[int]:
        messages = self.renderer.render(problem)
        if assistant_prefix:
            messages.append({"role": "assistant", "content": assistant_prefix})
            return self.encode_messages(messages, add_generation_prompt=False, continue_final_message=True)
        return self.encode_messages(messages, add_generation_prompt=True)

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

    def observe(
        self, problem: Problem, rollout: Rollout, *, measurements: Mapping[str, ObservationMeasurement] | None = None,
    ) -> ResponseObservation:
        response = self.decode(rollout.tokens)
        answer, correct = self.renderer.grade(problem, response)
        observation = ResponseObservation(problem, rollout, response, answer, correct)
        if measurements:
            observation = replace(observation, measurements={
                name: measure(observation, self.renderer, self.decode) for name, measure in measurements.items()
            })
        return observation

    def correct(self, problem: Problem, rollout: Rollout) -> bool:
        return self.observe(problem, rollout).correct

    async def evaluate(
        self, sampler: PolicySampler, policy: PolicyRef, problems: Sequence[Problem], parameters: SamplingParams,
    ) -> tuple[tuple[RolloutGroup, ...], float]:
        groups = tuple(await self.sample_groups(sampler, policy, problems, 1, parameters))
        accuracy = fmean(self.correct(group.problem, group.completions[0]) for group in groups)
        return groups, accuracy
