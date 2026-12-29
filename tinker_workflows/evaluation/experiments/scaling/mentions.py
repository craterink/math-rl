"""Locate the first literal gold numeral in the reasoning channel without saving traces."""
import argparse
import asyncio
from bisect import bisect_left, bisect_right
from decimal import Decimal
from itertools import accumulate
import json
from pathlib import Path
import random
import re

import httpx
from tinker_workflows.evaluation.benchmarks import load_benchmark
from tinker_workflows.evaluation.chat import complete, messages
from tinker_workflows.evaluation.models import MODELS
from tinker_workflows.evaluation.protocol import grade_visible


NUMERAL = re.compile(r"(?<![\w.])[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w|\.\d)")


def first_match(text, gold):
    target = Decimal(gold.replace(",", ""))
    for match in NUMERAL.finditer(text):
        if Decimal(match.group().replace(",", "").replace("−", "-")) == target:
            return match
    return None


def inspect_mention(choice, gold):
    trace = choice["message"].get("reasoning_content") or ""
    match = first_match(trace, gold)
    position = None
    if match:
        chunks = [bytes(t["bytes"]) for t in choice["logprobs"]["content"]]
        start = b"".join(chunks).find(trace.encode())
        if start >= 0:
            ends = list(accumulate(map(len, chunks)))
            end = start + len(trace[:match.end()].encode())
            position = bisect_left(ends, end) - bisect_right(ends, start) + 1
    return dict(mentioned=bool(match), first_token=position)


async def run(output):
    rows = random.Random(2026).sample(load_benchmark("gsm8k"), 12)
    sem = asyncio.Semaphore(16)
    existing = [json.loads(line) for line in output.read_text().splitlines()] if output.exists() else []
    done = {(r["model"], r["id"]) for r in existing}
    async with httpx.AsyncClient() as client:
        async def sample(model, row):
            index, question, gold = row["eval_index"], row["question"], row["gold_answer"]
            if (model, index) in done:
                return
            async with sem:
                result = await complete(client, model, messages(question),
                                        inspect_choice=lambda choice: inspect_mention(choice, gold))
            _, correct = grade_visible(result.pop("visible"), gold)
            record = dict(model=model, id=index, correct=correct, gold_in_question=bool(first_match(question,gold)),
                          **result)
            with output.open("a") as f:
                f.write(json.dumps(record) + "\n")
        await asyncio.gather(*(sample(model,row) for row in rows for model in MODELS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    asyncio.run(run(parser.parse_args().output))
