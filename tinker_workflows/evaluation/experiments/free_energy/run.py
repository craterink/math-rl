"""Calibrate at T=.5, then evaluate independent trajectories on matched level 1/3/5 items."""
import argparse
import asyncio
import itertools
import json
import math
import random
from pathlib import Path
from statistics import mean

import httpx
from datasets import load_dataset
from tinker_workflows.evaluation.chat import complete, messages
from tinker_workflows.evaluation.protocol import grade_visible

MODEL = "openai/gpt-oss-120b"
LEVELS = [1, 3, 5]
TEMPERATURES = [.5, 1., 1.25, 1.5, 1.75, 2.]
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"

def match(rows, locked=()):
    lengths = {}
    for item in sorted({r["item"] for r in rows}):
        good = [r["tokens"] for r in rows if r["item"] == item and r["correct"] and r["finish"] == "stop"]
        if len(good) >= 2:
            lengths[item] = mean(good)
    pools = [sorted({r["item"] for r in rows if r["level"] == level and r["item"] in lengths}) for level in LEVELS]
    candidates = []
    for triple in itertools.product(*pools):
        values = [lengths[i] for i in triple]
        spread = max(values) / min(values)
        if spread <= 1.15:
            candidates.append((spread, triple))
    chosen, used = list(locked), {i for triple in locked for i in triple}
    for _, triple in sorted(candidates):
        if len(chosen) == 4:
            break
        if not used.intersection(triple):
            chosen.append(triple)
            used.update(triple)
        if len(chosen) == 4:
            break
    return chosen, lengths

async def run(out, confirmation_only=False):
    out.mkdir(parents=True, exist_ok=True)
    data = load_dataset("HuggingFaceH4/MATH-500", revision=REVISION, split="test")
    rng = random.Random(673)
    items = [i for level in LEVELS for i in rng.sample([i for i,r in enumerate(data) if int(r["level"]) == level],12)]
    semaphore = asyncio.Semaphore(32)
    async with httpx.AsyncClient() as client:
        async def draw(phase, item, temp, seed, cap):
            path = out / f"{phase}-{item}-{temp:g}-{seed}.json"
            if path.exists():
                return json.loads(path.read_text())
            problem = data[item]
            async with semaphore:
                result = await complete(client, MODEL, messages(problem["problem"],True), budget=cap,
                                        temperature=temp, seed=seed, measure=False)
            answer, correct = grade_visible(result["visible"], problem["answer"])
            row = dict(phase=phase, item=item, level=int(problem["level"]), temperature=temp, seed=seed, cap=cap,
                       answer=answer, correct=correct, finish=result["finish"], tokens=result["tokens"], prompt_tokens=result["prompt_tokens"])
            path.write_text(json.dumps(row))
            return row
        jobs = [(i,.5,s,4096) for i in items for s in range(3)]
        rng.shuffle(jobs)
        calibration = await asyncio.gather(*(draw("cal",*job) for job in jobs))
        triples, lengths = match(calibration)
        if not triples:
            raise ValueError("No matched triplet at the prespecified 15% caliper")
        initial_matched = {i for triple in triples for i in triple}
        if len(triples) < 4 and not confirmation_only:
            extra_rng = random.Random(674)
            extra = [i for level in LEVELS for i in extra_rng.sample(
                [i for i,r in enumerate(data) if int(r["level"]) == level and i not in items],12)]
            calibration += await asyncio.gather(*(draw("cal",i,.5,seed,4096) for i in extra for seed in range(3)))
            triples, lengths = match(calibration, triples)
        print("Matched triplets",[(triple,[lengths[i] for i in triple]) for triple in triples],flush=True)
        jobs = [(i,t,seed,math.ceil(10*lengths[i])) for triple in triples for i in triple
                for t in TEMPERATURES for seed in range(100,104)]
        matched = {i for triple in triples for i in triple}
        extra_jobs = []
        for level in LEVELS:
            candidates = [i for i in items if int(data[i]["level"]) == level
                          and all(r["correct"] and r["finish"] == "stop" for r in calibration if r["item"] == i)]
            for i in sorted(candidates,key=lambda i:(i not in initial_matched,i))[:2]:
                cap = math.ceil(10*lengths[i])
                extra_jobs.extend(("confirm",i,.5,seed,cap) for seed in range(200,232))
                if i not in matched:
                    extra_jobs.extend(("hot",i,t,seed,cap) for t in TEMPERATURES[1:] for seed in range(100,104))
        all_jobs = extra_jobs if confirmation_only else [("eval",*j) for j in jobs] + extra_jobs
        rng.shuffle(all_jobs)
        await asyncio.gather(*(draw(*job) for job in all_jobs))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--confirmation-only", action="store_true", help="Skip the main sweep when already running")
    args = parser.parse_args()
    asyncio.run(run(args.output,args.confirmation_only))
