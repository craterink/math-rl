"""One reasoning trace and one instant answer per model and problem."""
import asyncio
import json
import math
from pathlib import Path

from tinker_workflows.data.problem import matches_math
from tinker_workflows.evaluation.experiments.difficulty import clean, first_box_end, instant_correct, math_panel
from tinker_workflows.evaluation.formatting import BOXED

SCORES = {"Qwen3.5-4B": 74.0, "Qwen3.5-9B": 83.2, "Qwen3.6-35B-A3B": 90.7, "Qwen3.5-397B-A17B": 94.8}
OUTPUT = Path("qwen-difficulty.jsonl")


def measure(tok, gold, tokens, logprobs, capped, thinking):
    if not tokens or len(tokens) != len(logprobs) or not all(map(math.isfinite, logprobs)):
        raise ValueError("Incomplete token log probabilities")

    def visible(ids):
        return clean(tok.decode(ids).partition("</think>")[2].split("<|im_end|>")[0])

    if thinking:
        first = BOXED.first_correct_token(tokens, gold, visible)
        correct = matches_math(BOXED.extract_answer(visible(tokens)), gold)
    else:
        correct = instant_correct(tok.decode(tokens), gold)
        end = next((n for n in range(1, len(tokens) + 1) if first_box_end(tok.decode(tokens[:n]))), None)
        first = end if correct else None
        logprobs = logprobs[:end]
        capped = capped and end is None

    return dict(correct=correct, first=first, cap=capped, length=len(logprobs),
                total=sum(logprobs), prefix=sum(logprobs[:1024]))


async def main():
    import tinker
    from transformers import AutoTokenizer

    panel = [row for row in math_panel() if row[0] == "L3"]
    previous = OUTPUT.read_text().splitlines() if OUTPUT.exists() else []
    done = {(r["model"], r["index"], r["thinking"]) for r in map(json.loads, previous)}

    async def evaluate(name):
        tok = AutoTokenizer.from_pretrained("Qwen/" + name)
        sampler = await client.create_sampling_client(base_model="Qwen/" + name)
        gate = asyncio.Semaphore(5)

        async def sample(index, question, gold, thinking):
            if (name, index, thinking) in done:
                return
            suffix = BOXED.prompt_suffix if thinking else (
                r" Give only the final answer in \boxed{} format. Do not explain or show your work."
            )
            text = tok.apply_chat_template([dict(role="user", content=question + suffix)],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
            if not text.rstrip().endswith("<think>" if thinking else "</think>"):
                raise ValueError(f"Unexpected thinking template for {name}")
            ids = tok.encode(text if thinking else text + r"\boxed{", add_special_tokens=False)
            params = tinker.SamplingParams(temperature=1, top_p=1, top_k=-1,
                                           max_tokens=8192 if thinking else 128,
                                           seed=index + (20261220 if thinking else 731),
                                           stop=[tok.convert_tokens_to_ids("<|im_end|>")])
            async with gate:
                result = await sampler.sample(prompt=tinker.ModelInput.from_ints(ids),
                                              num_samples=1, sampling_params=params)
            seq = result.sequences[0]
            row = measure(tok, gold, seq.tokens, seq.logprobs, seq.stop_reason == "length", thinking)
            with OUTPUT.open("a") as stream:
                print(json.dumps(dict(model=name, score=SCORES[name], index=index, thinking=thinking, **row)), file=stream)

        await asyncio.gather(*(sample(i, q, gold, mode) for _, i, q, gold in panel for mode in (True, False)))

    with tinker.ServiceClient() as client:
        await asyncio.gather(*map(evaluate, SCORES))


if __name__ == "__main__":
    asyncio.run(main())
