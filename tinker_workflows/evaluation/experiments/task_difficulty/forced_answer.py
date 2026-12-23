"""Probe whether a policy can answer correctly from a given reasoning prefix."""

from collections.abc import Sequence
from dataclasses import dataclass

from tinker_workflows.data.problem import Problem
from tinker_workflows.evaluation.observations import ResponseObservation
from tinker_workflows.experiments.rollouts import CachedSampler
from tinker_workflows.training.backend import FixedPolicySampler, SamplingParams
from tinker_workflows.training.evaluation import PolicyEvaluator

from .reasoning import ReasoningInterruption


@dataclass(frozen=True)
class ForcedAnswerObservation:
    budget: int
    thinking_tokens: int
    response: ResponseObservation

    @property
    def correct(self) -> bool:
        return self.response.correct


@dataclass(frozen=True)
class ForcedAnswerEvaluator:
    interruption: ReasoningInterruption
    evaluator: PolicyEvaluator
    parameters: SamplingParams

    async def evaluate(
        self, sampler: FixedPolicySampler | CachedSampler, problem: Problem, prompt: list[int],
        thinking: Sequence[int], budgets: Sequence[int], *, instant_prompt: list[int] | None = None,
    ) -> list[ForcedAnswerObservation]:
        """Probe a shared reasoning trace at each budget, including natural early stops."""
        outcomes: list[ForcedAnswerObservation] = []
        responses: dict[tuple[int, ...], ResponseObservation] = {}
        for budget in budgets:
            prefix = thinking[:budget]
            answer_prompt = (
                instant_prompt if budget == 0 and instant_prompt is not None
                else self.interruption.construct_answer_prompt(prompt, prefix)
            )
            # After natural thinking ends, larger budgets have the same answer prompt.
            key = tuple(answer_prompt)
            if key not in responses:
                rollout = await sampler.sample_one(answer_prompt, self.parameters)
                responses[key] = self.evaluator.observe(problem, rollout)
            outcomes.append(ForcedAnswerObservation(budget, len(prefix), responses[key]))
        return outcomes
