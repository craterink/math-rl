"""Evaluate both Inkling Mini checkpoints as continuations of the same math worksheet."""
import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import httpx
from datasets import load_dataset

from tinker_workflows.evaluation.chat import URL
from tinker_workflows.evaluation.protocol import FEWSHOT, SUFFIX, grade_visible

MODELS = ["thinkingmachines/Inkling-2-Mini-Base", "thinkingmachines/Inkling-2-Mini"]
TEMPERATURES = [0.7, 1.0, 1.25, 1.5, 1.75, 2.0]

async def run(directory):
    data = load_dataset("HuggingFaceH4/MATH-500", revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", split="test")
    ids = random.Random(952).sample([i for i, r in enumerate(data) if int(r["level"]) == 5], 24)
    directory.mkdir(parents=True, exist_ok=True)
    concurrency = asyncio.Semaphore(32)
    async with httpx.AsyncClient(timeout=240) as client:
        async def draw(model, i, temp, seed):
            path = directory / f"{model.split('/')[-1]}-{i}-{temp}-{seed}.json"
            if path.exists():
                return
            prompt = (f"Problem: {FEWSHOT[0]['content']}\nSolution: {FEWSHOT[1]['content']}\n\n"
                      f"Problem: {data[i]['problem']}{SUFFIX}\nSolution:")
            async with concurrency:
                response = await client.post(URL.replace("/chat/completions", "/completions"),
                    headers={"Authorization": "Bearer " + os.environ["TINKER_API_KEY"]},
                    json=dict(model=model, prompt=prompt, max_tokens=2048, temperature=temp,
                              seed=seed, stop=["\nProblem:"]))
                if response.is_error:
                    raise RuntimeError(f"{response.status_code}: {response.text[:400]}")
                choice = response.json()["choices"][0]
                answer, correct = grade_visible(choice["text"], data[i]["answer"])
                path.write_text(json.dumps(dict(model=model, problem=i, temperature=temp, seed=seed,
                        text=choice["text"], answer=answer, correct=correct, finish=choice["finish_reason"])))
        jobs = [(m,i,t,s) for m in MODELS for i in ids for t in TEMPERATURES for s in range(2)]
        random.Random(31).shuffle(jobs)
        await asyncio.gather(*(draw(*job) for job in jobs))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    asyncio.run(run(parser.parse_args().directory))
