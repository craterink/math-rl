"""Collect paired temperature outcomes and top-20 probability summaries."""
import argparse
import asyncio
import json
import math
import random
from pathlib import Path

import httpx
from datasets import load_dataset

from tinker_workflows.evaluation.chat import complete, messages
from tinker_workflows.evaluation.protocol import grade_visible

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"

def summarize(choice):
    result = []
    for position in choice["logprobs"]["content"]:
        probs = sorted((math.exp(e["logprob"]) for e in position["top_logprobs"]), reverse=True)
        if not probs or sum(probs) > 1.001:
            raise ValueError("Invalid top-token probabilities")
        tail = max(0, 1 - sum(probs))
        bits = -sum(p * math.log2(p) for p in [*probs, tail] if p)
        size = next((n for n in range(1,len(probs)+1) if sum(probs[:n]) >= .2), len(probs)+1)
        result.append([bits, tail, size])
    return result

async def main(directory):
    import os
    from tinker_workflows.evaluation.chat import URL
    directory.mkdir(parents=True, exist_ok=True)
    data = load_dataset("HuggingFaceH4/MATH-500", revision=REVISION, split="test")
    rng = random.Random(952)
    limit = asyncio.Semaphore(8)
    async with httpx.AsyncClient(timeout=240) as client:
        async def run(level, index, temp, probabilities=False):
            name = f"nucleus-{level}-{index}" if probabilities else f"math-{index}-{temp}-0"
            path = directory / (name+".json")
            if path.exists():
                return
            example = data[index]
            prompt = messages(example["problem"], True)
            async with limit:
                if probabilities:
                    response = await client.post(URL, headers={"Authorization":"Bearer "+os.environ["TINKER_API_KEY"]},
                        json=dict(model=MODEL, messages=prompt, temperature=1, seed=0, max_tokens=4096,
                                  logprobs=True, top_logprobs=20))
                    response.raise_for_status()
                    row = summarize(response.json()["choices"][0])
                else:
                    result = await complete(client, MODEL, prompt, temperature=temp, seed=0, budget=4096, measure=False)
                    answer, correct = grade_visible(result["visible"], example["answer"])
                    row = dict(eval_index=index, level=level, t=temp, answer=answer, correct=correct, finish=result["finish"])
            path.write_text(json.dumps(row))
        jobs = []
        for level in [1,3,5]:
            pool = [i for i,r in enumerate(data) if int(r["level"]) == level]
            for index in rng.sample(pool,16):
                jobs.extend(run(level,index,v/10) for v in range(10,16))
                jobs.append(run(level,index,1,True))
        await asyncio.gather(*jobs)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    asyncio.run(main(parser.parse_args().directory))
