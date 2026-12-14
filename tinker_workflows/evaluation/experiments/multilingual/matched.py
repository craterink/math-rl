"""Compare translated MathMist items at exactly equal rendered input lengths."""
import argparse
import asyncio
import json
from pathlib import Path
import random

import httpx
from tinker_workflows.evaluation.benchmarks import load_mathmist
from tinker_workflows.evaluation.chat import complete, messages
from tinker_workflows.evaluation.protocol import grade_visible

LANGS = ("english", "french", "hausa", "amharic")
MODELS = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.6-35B-A3B", "Qwen/Qwen3.5-397B-A17B")


async def run(path):
    data = {lang: {r["eval_index"]: r for r in load_mathmist(lang)} for lang in LANGS}
    ids = random.Random(2026).sample(sorted(data["english"]), 12)
    done = {tuple(json.loads(line)[k] for k in ("model", "id")) for line in path.read_text().splitlines()} if path.exists() else set()
    sem = asyncio.Semaphore(8)
    async with httpx.AsyncClient() as client:
        async def compare(model, index):
            if (model, index) in done:
                return
            async with sem:
                async def measure(lang, padding, budget):
                    question = data[lang][index]["question"]
                    prompt = messages(" ." * padding + "\n" + question)
                    return await complete(client, model, prompt, budget=budget, measure=False)
                raw = await asyncio.gather(*(measure(lang, 0, 1) for lang in LANGS))
                target = max(r["prompt_tokens"] for r in raw) + 4
                async def draw(lang, size):
                    padding = target - size
                    for _ in range(5):
                        check = await measure(lang, padding, 1)
                        delta = target - check["prompt_tokens"]
                        if delta == 0:
                            break
                        padding += delta
                    else:
                        raise ValueError(f"Could not match {model} {lang} {index}")
                    out = await measure(lang, padding, 4096)
                    if out["prompt_tokens"] != target:
                        raise ValueError("Final prompt length changed")
                    _, correct = grade_visible(out.pop("visible"), data[lang][index]["gold_answer"])
                    return dict(language=lang, original_tokens=size, padding=padding, correct=correct, **out)
                rows = await asyncio.gather(*(draw(lang, r["prompt_tokens"]) for lang,r in zip(LANGS,raw)))
                with path.open("a") as f:
                    f.write(json.dumps(dict(model=model,id=index,rows=rows))+"\n")
        await asyncio.gather(*(compare(model,i) for i in ids for model in MODELS))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    asyncio.run(run(parser.parse_args().output))
