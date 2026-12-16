"""Assemble chat prompts for single-problem math rollouts."""

from collections.abc import Sequence
from dataclasses import dataclass

from tinker_workflows.evaluation.formatting import Formatter


@dataclass(frozen=True)
class Renderer:
    formatter: Formatter
    few_shot: Sequence[dict[str, str]] = ()
    nudges: Sequence[str] = ()

    def render(self, problem):
        suffix = self.formatter.prompt_suffix
        if self.nudges:
            suffix += "\n" + "\n".join(self.nudges)
        return [*self.few_shot, {"role": "user", "content": problem + suffix}]
