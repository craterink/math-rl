"""Evaluate both Inkling Mini checkpoints as continuations of the same math worksheet."""
import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import httpx

from tinker_workflows.data.benchmarks import load_benchmark
from tinker_workflows.data.few_shot import load_few_shot
from tinker_workflows.evaluation.chat import URL
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import MessageRenderer

MODELS = ["thinkingmachines/Inkling-2-Mini-Base", "thinkingmachines/Inkling-2-Mini"]
TEMPERATURES = [0.7, 1.0, 1.25, 1.5, 1.75, 2.0]

async def run(directory: Path, few_shot: str = "strawberry") -> None:
    examples = load_few_shot(few_shot, Path.cwd(), BOXED)
    rows = {row["eval_index"]: row for row in load_benchmark("math500", level=5)}
    ids = random.Random(952).sample(list(rows), 24)
    renderer = MessageRenderer(BOXED, examples)
    directory.mkdir(parents=True, exist_ok=True)
    preset_path = directory / ".few-shot"
    if not preset_path.exists():
        # Earlier runs always used the strawberry prompt.
        previous = load_few_shot("strawberry", Path.cwd(), BOXED) if any(directory.glob("*.json")) else examples
        if previous != examples:
            raise ValueError("Use a different output directory for a different few-shot prompt.")
        try:
            with preset_path.open("x") as file:
                json.dump(examples, file)
        except FileExistsError:
            pass
    if json.loads(preset_path.read_text()) != examples:
        raise ValueError("Use a different output directory for a different few-shot prompt.")
    concurrency = asyncio.Semaphore(32)
    async with httpx.AsyncClient(timeout=240) as client:
        async def draw(model, i, temp, seed):
            path = directory / f"{model.split('/')[-1]}-{i}-{temp}-{seed}.json"
            if path.exists():
                return
            prompt = renderer.render_worksheet(rows[i])
            async with concurrency:
                response = await client.post(URL.replace("/chat/completions", "/completions"),
                    headers={"Authorization": "Bearer " + os.environ["TINKER_API_KEY"]},
                    json=dict(model=model, prompt=prompt, max_tokens=2048, temperature=temp,
                              seed=seed, stop=["\nProblem:"]))
                if response.is_error:
                    raise RuntimeError(f"{response.status_code}: {response.text[:400]}")
                choice = response.json()["choices"][0]
                answer, correct = renderer.answer_formatter.grade(choice["text"], rows[i]["gold_answer"])
                path.write_text(json.dumps(dict(model=model, problem=i, temperature=temp, seed=seed,
                        text=choice["text"], answer=answer, correct=correct, finish=choice["finish_reason"])))
        jobs = [(m,i,t,s) for m in MODELS for i in ids for t in TEMPERATURES for s in range(2)]
        random.Random(31).shuffle(jobs)
        await asyncio.gather(*(draw(*job) for job in jobs))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--few-shot", default="strawberry", metavar="NAME|off|FILE")
    args = parser.parse_args()
    asyncio.run(run(args.directory, args.few_shot))
