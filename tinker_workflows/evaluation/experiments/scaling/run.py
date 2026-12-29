"""Matched GSM8K, MATH-500 and GSM-Symbolic model panel."""
import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import random

import httpx
from datasets import load_dataset
from tinker_workflows.evaluation.benchmarks import load_benchmark
from tinker_workflows.evaluation.chat import complete, messages
from tinker_workflows.evaluation.protocol import grade_visible

from tinker_workflows.evaluation.models import MODELS


def cases():
    rng = random.Random(2026)
    for row in rng.sample(load_benchmark("gsm8k"), 12):
        for shot in (False, True):
            yield "gsm8k", str(row["eval_index"]), shot, row["question"], row["gold_answer"], None
    math = load_dataset("HuggingFaceH4/MATH-500", split="test", revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
    for level in (1, 4, 5):
        for i in rng.sample([i for i, r in enumerate(math) if r["level"] == level], 6):
            yield "math500", str(i), False, math[i]["problem"], math[i]["answer"], level
    data = load_dataset("apple/GSM-Symbolic", data_files={"test": "main/test.jsonl"}, revision="6805f86b88796aa34272c26854eb2b740846e6e5", split="test")
    groups = defaultdict(list)
    for row in data:
        groups[row["id"]].append(row)
    paraphrases = json.loads(Path(__file__).with_name("paraphrases.json").read_text())
    for template in rng.sample(sorted(groups), 8):
        for row in rng.sample(groups[template], 3):
            index = f"{template}/{row['instance']}"
            gold = row["answer"].rsplit("####", 1)[1].strip()
            yield "symbolic", index, False, row["question"], gold, template
            if index in paraphrases:
                yield "paraphrase", index, False, paraphrases[index], gold, template


async def run(path):
    tasks = list(cases())
    existing = [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    seen = {(r["model"], r["dataset"], r["id"], r["few_shot"]) for r in existing}
    sem = asyncio.Semaphore(16)
    async with httpx.AsyncClient() as client:
        async def sample(model, dataset, index, shot, question, gold, group):
            if (model, dataset, index, shot) in seen:
                return
            async with sem:
                out = await complete(client, model, messages(question, shot), temperature=0 if dataset in ("paraphrase", "symbolic") else 1)
            _, correct = grade_visible(out.pop("visible"), gold)
            row = dict(model=model, dataset=dataset, id=index, few_shot=shot, group=group, correct=correct, **out)
            with path.open("a") as f:
                f.write(json.dumps(row)+"\n")
        await asyncio.gather(*(sample(model, *case) for case in tasks for model in MODELS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    asyncio.run(run(parser.parse_args().output))
