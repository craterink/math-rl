"""Regrade the original seeded panel with native parsers, using saved tokens."""

import argparse
from dataclasses import asdict
from pathlib import Path

from tinker_workflows.data.selection import load_benchmark_panel
from tinker_workflows.experiments.manifest import write_manifest
from tinker_workflows.experiments.results import load_results, save_results
from tinker_workflows.experiments.rollouts import iter_rollouts
from tinker_workflows.model_registry import MODEL_PROFILES
from tinker_workflows.training.backend import Rollout

from .configs import DifficultyConfig
from .evaluators import evaluators
from .run import grade_pair
from .schema import DifficultyResult, CACHE, LEGACY, results_path


def regrade(archive: Path, database: Path) -> None:
    config = DifficultyConfig()
    panel = list(load_benchmark_panel(config.panel, seed=config.seed))
    by_model = {
        profile.model_id: (name, evaluators(name, config.instant_prefix, effort=config.thinking_effort,
                                               reasoning_thinking=config.reasoning_thinking, instant_thinking=config.instant_thinking)[:2])
        for name, profile in MODEL_PROFILES.items() if name != "inkling"
    }
    draws: dict[tuple[str, int, int], Rollout] = {}
    for request, rollout in iter_rollouts(database):
        if request["model"] not in by_model:
            continue
        params = request["parameters"]
        if params["seed"] != config.seed or params["temperature"] != config.temperature:
            continue
        if params["top_p"] != 1.0 or params["top_k"] != -1:
            continue
        if params["max_tokens"] not in (config.reasoning_budget, config.instant_budget):
            continue
        name, pair = by_model[request["model"]]
        mode = int(params["max_tokens"] == config.instant_budget)
        evaluator = pair[mode]
        prompt = evaluator.tokenizer.decode(request["prompt"])
        # Match the full formatted user message and require exactly one problem.
        matches = [problem.eval_index for _, problem in panel
                   if evaluator.renderer.render(problem)[0]["content"] in prompt]
        if len(matches) != 1:
            raise ValueError(f"Expected one matching question for {name}, got {matches}")
        key = (name, matches[0], mode)
        if key in draws:
            raise ValueError(f"Multiple archived draws for {key}")
        draws[key] = rollout

    # Inkling was already graded with TML's native parser. Its raw draws
    # predate the cache, so preserve the original scored reference.
    reference = load_results(archive / "results.jsonl", DifficultyResult)
    if {(r.group, r.eval_index) for r in reference} != {(g, p.eval_index) for g, p in panel}:
        raise ValueError("Inkling reference does not match the question panel")
    save_results(results_path("inkling", archived=True), DifficultyResult, reference)
    for name, (reasoning, instant) in by_model.values():
        rows = [
            grade_pair(group, problem, reasoning, instant,
                       draws[name, problem.eval_index, 0], draws[name, problem.eval_index, 1])
            for group, problem in panel
        ]
        output = results_path(name, archived=True)
        save_results(output, DifficultyResult, rows)
        write_manifest(
            output, "native_regrade", DifficultyResult, seed=config.seed,
            configuration={**asdict(config), "model": name, "archive": str(archive), "database": str(database),
                           "renderer_version": "0.5.2"},
        )
        print(f"{name}: {sum(r.final_correct for r in rows)}/{len(rows)} reasoning; "
              f"{sum(r.instant_correct for r in rows)}/{len(rows)} instant", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive-dir", type=Path, default=LEGACY)
    parser.add_argument("--database", type=Path, default=CACHE)
    args = parser.parse_args()
    regrade(args.archive_dir, args.database)
