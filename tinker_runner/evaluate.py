"""Evaluate a saved Tinker sampler checkpoint on a math dataset."""
import argparse
import asyncio
import json
import os
from pathlib import Path

import tinker
from transformers import AutoTokenizer

from tinker_runner.protocol import FEWSHOT, MODEL, SUFFIX, grade_completion, load_dataset

ROOT = Path(__file__).resolve().parent


async def main(dataset, checkpoint, output):
    if not os.environ.get("TINKER_API_KEY"):
        config = ROOT / ".env"
        line = config.read_text().strip() if config.is_file() else ""
        key, separator, value = line.partition("=")
        if key != "TINKER_API_KEY" or not separator or not value:
            raise SystemExit("Set TINKER_API_KEY in the local .env file.")
        os.environ[key] = value

    rows = load_dataset(dataset)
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
            answer, correct = grade_completion(decoded, row["gold_answer"])
            return dict(**row, answer=answer, correct=correct, tokens=len(generated), response=decoded)

        results = await asyncio.gather(*(evaluate(row) for row in rows))

    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results)
    )
    for row in results:
        print(row["eval_index"], row["answer"], row["gold_answer"], row["correct"], row["tokens"])
    print(f"Passed {sum(row['correct'] for row in results)}/{len(results)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=Path, default=Path("tinker_runner/rollouts.jsonl"))
    parser.add_argument("--checkpoint", required=True, help="Tinker sampler checkpoint path")
    args = parser.parse_args()
    asyncio.run(main(args.dataset, args.checkpoint, args.output))
