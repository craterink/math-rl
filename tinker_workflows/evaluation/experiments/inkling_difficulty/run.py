"""Paired 4K/8K decoding on frozen Inkling 2 Mini."""
import asyncio
import json
import math
import random
import re
from pathlib import Path

from tinker_workflows.data.huggingface import load_rows
from tinker_workflows.data.math import load_math500
from tinker_workflows.data.problem import matches_math
from tinker_workflows.evaluation.formatting import BOXED

MODEL = "thinkingmachines/Inkling-2-Mini"
BLOCK = 4096
OUTPUT = Path("inkling-difficulty.jsonl")
CONTESTS = [
    ("AIME", "aime_2026", "d61f486805306e6e6b5913504c07763a99e1b112", 6000),
    ("HMMT", "hmmt_feb_2026", "589a53fe152febc0f4f99f3e561007bf8da8e664", 7000),
]


def problems():
    rng = random.Random(94)
    rows = load_math500()
    for level in range(1, 6):
        subset = [r for r in rows if r.level == level]
        for row in rng.sample(subset, 25):
            yield f"L{level}", row.eval_index, row.question, row.gold_answer
    for group, name, revision, offset in CONTESTS:
        for row in load_rows(f"MathArena/{name}", split="train", revision=revision):
            gold = str(row["answer"]).replace(r"\\", "\\")
            yield group, offset + row["problem_idx"], row["problem"], gold


def clean(text):
    # Ignore cosmetic LaTeX spacing between matrix rows.
    return re.sub(r"(?<=\\\\)\[[-.0-9]+(?:pt|em|ex)\]", "", text)


def visible(text):
    return clean("".join(part.split("<|end_message|>", 1)[0]
                         for part in text.split("<|content_text|>")[1:]))


def instant_correct(text, gold):
    # The prompt already contains the opening box. Ignore any later answers.
    depth = 1
    for index, char in enumerate(text):
        if index and text[index - 1] == "\\":
            continue
        depth += (char == "{") - (char == "}")
        if depth == 0:
            answer = clean(text[:index].strip())
            leak = re.search(r"<\||\\boxed|\b(because|therefore|since|hence|thus|first we)\b", answer, re.I)
            return bool(answer and not leak and matches_math(answer, gold))
    return False


def measure(tok, group, index, gold, tokens, logprobs, capped, instant):
    if not tokens or len(tokens) != len(logprobs) or not all(map(math.isfinite, logprobs)):
        raise ValueError(f"Missing or invalid log probabilities for {index}")

    def decode(ids):
        return visible(tok.decode(ids, skip_special_tokens=False))

    def correct(ids):
        return matches_math(BOXED.extract_answer(decode(ids)), gold)

    return dict(group=group, index=index, total=sum(logprobs), length=len(tokens),
                first=BOXED.first_correct_token(tokens, gold, decode), cap=capped,
                initial=correct(tokens[:BLOCK]), correct=correct(tokens), instant=instant)


async def main():
    import tinker
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision="5703cc202c340ac1bfcaa761345d5fd4cfc1d21c")
    done = {r["index"] for r in map(json.loads, OUTPUT.read_text().splitlines())} if OUTPUT.exists() else set()
    gate = asyncio.Semaphore(12)

    def prompt(text):
        rendered = tok.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                           reasoning_effort="minimal", add_generation_prompt=True)
        return tok.encode(rendered, add_special_tokens=False)

    async def sample(ids, seed, direct=False):
        stops = [tok.eos_token_id]
        if direct:
            stops.append(tok.convert_tokens_to_ids("<|end_message|>"))
        params = tinker.SamplingParams(temperature=1, top_p=1, top_k=-1, seed=seed,
                                       stop=stops, max_tokens=128 if direct else BLOCK)
        async with gate:
            result = await sampler.sample(prompt=tinker.ModelInput.from_ints(ids),
                                          num_samples=1, sampling_params=params)
        return result.sequences[0]

    async def evaluate(group, index, question, gold):
        ids = prompt(question + BOXED.prompt_suffix)
        seed = 20261220 + index
        first = await sample(ids, seed)
        tokens, logprobs = list(first.tokens), list(first.logprobs)
        capped = first.stop_reason == "length"
        if capped:
            if len(tokens) != BLOCK:
                raise ValueError("Unexpected truncation before the first budget")
            extra = await sample(ids + tokens, seed + 1_000_000)
            tokens.extend(extra.tokens)
            logprobs.extend(extra.logprobs)
            capped = extra.stop_reason == "length"

        direct = prompt(question + r" Give only the final answer in \boxed{} format. Do not explain or show your work.")
        direct += tok.encode(r"<|message_model|><|content_text|>\boxed{", add_special_tokens=False)
        response = await sample(direct, 731 + index, direct=True)
        instant = instant_correct(tok.decode(response.tokens), gold)
        row = measure(tok, group, index, gold, tokens, logprobs, capped, instant)
        with OUTPUT.open("a") as stream:
            print(json.dumps(row), file=stream)

    with tinker.ServiceClient() as client:
        sampler = await client.create_sampling_client(base_model=MODEL + ":peft:65536:free")
        await asyncio.gather(*(evaluate(*p) for p in problems() if p[1] not in done))


if __name__ == "__main__":
    asyncio.run(main())
