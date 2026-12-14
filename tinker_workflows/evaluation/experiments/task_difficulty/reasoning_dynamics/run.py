"""Measure the six sections of a scaffolded, visible MATH solution."""
import argparse
import asyncio
from bisect import bisect_right
from itertools import accumulate
import json
from pathlib import Path
import random
import re

import httpx
from datasets import load_dataset

from tinker_workflows.evaluation.chat import complete
from tinker_workflows.evaluation.protocol import grade_visible

STAGES = ("Read/parse", "Retrieve knowledge", "Plan", "Implement/explore", "Verify", "Answer")
MODEL = "openai/gpt-oss-120b"
REVISION = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
INSTRUCTION = (
    "Present a complete worked mathematical solution using these six headings, "
    "in order, each on its own line, exactly as spelled below. Under Read/parse identify "
    "the givens and goal. Under Retrieve knowledge state the relevant facts. Under Plan "
    "outline the method. Under Implement/explore carry out the calculations. Under Verify "
    "check the result. Under Answer give only the final boxed answer.\n" + "\n".join(STAGES)
)


def measure(choice):
    visible = choice["message"].get("content") or ""
    # Allow Markdown decoration without counting it as part of the section.
    pattern = r"^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?(" + "|".join(map(re.escape, STAGES)) + r")[:* \t]*\r?$"
    headings = list(re.finditer(pattern, visible, re.MULTILINE | re.IGNORECASE))
    if [m[1].lower() for m in headings] != [s.lower() for s in STAGES]:
        return {"stage_tokens": None, "parse_status": "headings"}
    chunks = [bytes(t["bytes"]) for t in choice["logprobs"]["content"]]
    start = b"".join(chunks).rfind(visible.encode())
    if start < 0:
        return {"stage_tokens": None, "parse_status": "alignment"}
    ends = list(accumulate(map(len, chunks)))
    counts = {}
    for i, heading in enumerate(headings):
        stop = headings[i+1].start() if i+1 < len(headings) else len(visible)
        body = visible[heading.end():stop]
        if not body.strip():
            return {"stage_tokens": None, "parse_status": "empty"}
        lo = heading.end() + len(body) - len(body.lstrip())
        hi = heading.end() + len(body.rstrip())
        # Assign a token to the body when its final byte lies within the body.
        a, b = (start + len(visible[:offset].encode()) for offset in (lo, hi))
        counts[STAGES[i]] = bisect_right(ends,b) - bisect_right(ends,a)
    return {"stage_tokens": counts, "parse_status": "ok"}


async def run(path):
    dataset = load_dataset("HuggingFaceH4/MATH-500", split="test", revision=REVISION)
    rng = random.Random(2026)
    indices = [i for level in range(1,6) for i in rng.sample(
        [i for i,r in enumerate(dataset) if r["level"] == level], 20)]
    done = {json.loads(line)["index"] for line in path.read_text().splitlines()} if path.exists() else set()
    sem = asyncio.Semaphore(16)
    async with httpx.AsyncClient() as client:
        async def sample(i):
            r = dataset[i]
            async with sem:
                out = await complete(client, MODEL, [{"role":"user","content":r["problem"]+"\n\n"+INSTRUCTION}],
                                     budget=8192, temperature=1, seed=0, inspect_choice=measure)
            answer, correct = grade_visible(out.pop("visible"),r["answer"])
            row = dict(index=i, source_id=r["unique_id"], level=r["level"], subject=r["subject"],
                       answer=answer, gold=r["answer"], correct=correct, **out)
            with path.open("a") as f:
                f.write(json.dumps(row)+"\n")
        await asyncio.gather(*(sample(i) for i in indices if i not in done))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    asyncio.run(run(p.parse_args().output))
