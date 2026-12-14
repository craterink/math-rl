"""Run a paired MATH-500 pilot varying the number of worked examples."""
import argparse
import asyncio
from itertools import product
import json
from pathlib import Path
import random

import httpx
from datasets import load_dataset
from tinker_workflows.evaluation.chat import complete
from tinker_workflows.evaluation.protocol import FEWSHOT, SUFFIX, grade_visible

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
ADDITIONS = [
    ("What is three quarters of 28?", r"A quarter of 28 is 7, so three quarters is 21. \boxed{21}"),
    ("If three times a number plus 4 is 22, what is the number?",
     r"Subtract 4 to get 18, then divide by 3. \boxed{6}"),
    ("What is the area of a triangle with base 8 and height 5?",
     r"Half the base times the height is 8 times 5 divided by 2. \boxed{20}"),
]
SHOTS = (0, 1, 2, 4)
TEMPERATURES = (0.7, 1.35)
LEVELS = (1, 5)
SEEDS = range(4)
N_PER_LEVEL = 8

def examples(n):
    messages = list(FEWSHOT)
    for question, answer in ADDITIONS:
        messages.extend([dict(role="user", content=question + SUFFIX),
                         dict(role="assistant", content=answer)])
    return messages[:2*n]

def select_problems():
    dataset = load_dataset("HuggingFaceH4/MATH-500", revision=REVISION, split="test")
    rng = random.Random(952)
    selected = {}
    for level in LEVELS:
        rows = [i for i, row in enumerate(dataset) if int(row["level"]) == level]
        for i in rng.sample(rows, N_PER_LEVEL):
            selected[i] = dataset[i]
    return selected

async def run(output):
    output.mkdir(exist_ok=True, parents=True)
    selected = select_problems()
    jobs = list(product(selected, SHOTS, TEMPERATURES, SEEDS))
    random.Random(953).shuffle(jobs)
    sem = asyncio.Semaphore(48)
    async with httpx.AsyncClient() as client:
        async def draw(i, shots, temp, seed):
            path = output / f"{i}-{shots}-{temp}-{seed}.json"
            if path.is_file():
                return
            row = selected[i]
            prompt = examples(shots) + [dict(role="user", content=row["problem"] + SUFFIX)]
            async with sem:
                try:
                    result = await complete(client, MODEL, prompt, budget=4096, temperature=temp,
                                            seed=seed, measure=False)
                except httpx.HTTPStatusError as exc:
                    if (exc.response.status_code != 422 or
                            "model's output could not be converted" not in exc.response.text):
                        raise
                    result = dict(visible="", finish="renderer_error", tokens=None, prompt_tokens=None)
            answer, correct = grade_visible(result["visible"], row["answer"])
            record = dict(question=i, level=int(row["level"]), shots=shots, temp=temp, seed=seed,
                          correct=correct, answer=answer, finish=result["finish"],
                          tokens=result["tokens"], prompt_tokens=result["prompt_tokens"])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(record))
            tmp.replace(path)
        results = await asyncio.gather(*(draw(*job) for job in jobs), return_exceptions=True)
        failures = [r for r in results if isinstance(r, Exception)]
        if failures:
            raise RuntimeError(f"{len(failures)} incomplete attempts; rerun to resume") from failures[0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    asyncio.run(run(parser.parse_args().output))
