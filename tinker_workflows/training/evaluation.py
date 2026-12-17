"""Render prompts and grade rollouts from an open policy."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import fmean

from transformers import PreTrainedTokenizerBase

from tinker_workflows.data.benchmarks import Problem
from tinker_workflows.evaluation.rendering import Message, Renderer

from .backend import PolicyRef, PolicySampler, Rollout, SamplingParams


def encode_chat(
    tokenizer: PreTrainedTokenizerBase, messages: list[Message], *, add_generation_prompt: bool,
) -> list[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
    return tokenizer.encode(text, add_special_tokens=False)


@dataclass(frozen=True)
class RolloutGroup:
    problem: Problem
    prompt: list[int]
    completions: tuple[Rollout, ...]


@dataclass(frozen=True)
class PolicyEvaluator:
    renderer: Renderer
    tokenizer: PreTrainedTokenizerBase
    decode: Callable[[list[int]], str]
    grade: Callable[[Problem, Rollout], bool] | None = None

    def prompt(self, problem: Problem) -> list[int]:
        return encode_chat(self.tokenizer, self.renderer.render(problem), add_generation_prompt=True)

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

    def correct(self, problem: Problem, rollout: Rollout) -> bool:
        if self.grade is not None:
            return self.grade(problem, rollout)
        return self.renderer.formatter.grade(self.decode(rollout.tokens), problem["gold_answer"])[1]

    async def evaluate(
        self, sampler: PolicySampler, policy: PolicyRef, problems: Sequence[Problem], parameters: SamplingParams,
    ) -> tuple[tuple[RolloutGroup, ...], float]:
        groups = tuple(await self.sample_groups(sampler, policy, problems, 1, parameters))
        accuracy = fmean(self.correct(group.problem, group.completions[0]) for group in groups)
        return groups, accuracy
