"""Test immediate boxed answers on paired GSM8K items and reasoning settings."""
import argparse
import asyncio
import json
from pathlib import Path
import random

import httpx

from tinker_workflows.evaluation.benchmarks import load_benchmark
from tinker_workflows.evaluation.chat import complete
from tinker_workflows.evaluation.models import MODELS
from tinker_workflows.evaluation.protocol import grade_visible


def only_box(visible, answer):
    text = visible.strip()
    for left, right in [(r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")]:
        if text.startswith(left) and text.endswith(right):
            text = text[len(left):-len(right)].strip()
            break
    return answer is not None and text == r"\boxed{" + answer + "}"


async def run(output):
    rows = random.Random(2026).sample(load_benchmark("gsm8k"), 12)
    sem = asyncio.Semaphore(16)
    done = set()
    if output.exists():
        for line in output.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["id"], r["effort"]))
    async with httpx.AsyncClient() as client:
        async def sample(model, row, effort):
            index = row["eval_index"]
            if (model, index, effort) in done:
                return
            prompt = [{"role": "user", "content": row["question"] + r" Return only the final numerical answer in \boxed{}."}]
            async with sem:
                result = await complete(client, model, prompt, reasoning_effort=effort)
            visible = result.pop("visible")
            answer, correct = grade_visible(visible, row["gold_answer"])
            direct = only_box(visible, answer) and result["reasoning_tokens"] == 0
            record = dict(model=model, id=index, effort=effort, correct=correct, direct=direct,
                          only_box=only_box(visible, answer), answer=answer, **result)
            with output.open("a") as f:
                f.write(json.dumps(record) + "\n")
        await asyncio.gather(*(sample(model, row, effort) for model in MODELS for row in rows
                               for effort in (None, "low" if model.startswith("openai/") else "none")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    asyncio.run(run(parser.parse_args().output))
