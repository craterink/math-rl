"""Evaluate a saved Tinker sampler checkpoint on the GSM8K extensions."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import tinker
from math_verify import parse, verify
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3.5-4B"
SUFFIX = r" Write your answer in \boxed{} format."
FEWSHOT = [
    {"role": "user", "content": "How many r's are in strawberry?" + SUFFIX},
    {"role": "assistant", "content": r"Let's spell the word out and number all the letters: 1) s 2) t 3) r 4) a 5) w 6) b 7) e 8) r 9) r 10) y. We have r's at positions 3, 8, and 9. \boxed{3}"},
]


def last_box(text):
    start = text.rfind(r"\boxed{")
    if start == -1:
        return None
    start += len(r"\boxed{")
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i]
    return None


async def main(clauses, checkpoint):
    if not os.environ.get("TINKER_API_KEY"):
        key, separator, value = (ROOT / ".env").read_text().strip().partition("=")
        if key != "TINKER_API_KEY" or not separator or not value:
            raise SystemExit("Set TINKER_API_KEY in the local .env file.")
        os.environ[key] = value

    rows = [json.loads(line) for line in (ROOT / f"clauses-{clauses}.jsonl").read_text().splitlines()]
    assert len(rows) == 10 and len({row["eval_index"] for row in rows}) == 10
    with tinker.ServiceClient() as service:
        print("Opening the saved Tinker sampler", flush=True)
        sampler = await service.create_sampling_client(model_path=checkpoint)
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        stop = [tokenizer.convert_tokens_to_ids("<|im_end|>")]

        async def evaluate(row):
            messages = FEWSHOT + [{"role": "user", "content": row["question"] + SUFFIX}]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            tokens = tokenizer.encode(rendered, add_special_tokens=False)
            result = await sampler.sample(
                prompt=tinker.ModelInput.from_ints(tokens), num_samples=1,
                sampling_params=tinker.SamplingParams(max_tokens=1024, temperature=1.0, stop=stop),
            )
            generated = result.sequences[0].tokens
            decoded = tokenizer.decode(generated, skip_special_tokens=False)
            visible = decoded.split("</think>", 1)[1] if "</think>" in decoded else ""
            answer = last_box(visible)
            correct = bool(answer is not None and verify(
                parse("$" + row["gold_answer"] + "$"), parse("$" + answer + "$"),
            ))
            return dict(**row, answer=answer, correct=correct, tokens=len(generated), response=decoded)

        results = await asyncio.gather(*(evaluate(row) for row in rows))

    (ROOT / f"tinker-clauses-{clauses}-rollouts.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results)
    )
    for row in results:
        print(row["eval_index"], row["answer"], row["gold_answer"], row["correct"], row["tokens"])
    print(f"Passed {sum(row['correct'] for row in results)}/{len(results)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clauses", type=int, choices=(1, 2), default=2)
    parser.add_argument("--checkpoint", required=True, help="Tinker sampler checkpoint path")
    args = parser.parse_args()
    asyncio.run(main(args.clauses, args.checkpoint))
