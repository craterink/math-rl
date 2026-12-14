"""Write the difficulty pilot questions and split indices as JSONL to stdout."""
import json
import random

from datasets import load_dataset

from tinker_workflows.evaluation.benchmarks import load_benchmark


def main():
    rng = random.Random(2026)
    math = load_dataset("HuggingFaceH4/MATH-500", split="test",
                        revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
    rows = []
    for level in range(1, 6):
        indices = [i for i, row in enumerate(math) if row["level"] == level]
        for index in rng.sample(indices, 12):
            row = math[index]
            rows.append(dict(dataset="math500", level=level, source_index=index,
                             question=row["problem"], gold_answer=row["answer"]))
    for row in rng.sample(load_benchmark("gsm8k"), 32):
        rows.append(dict(dataset="gsm8k", level=None, source_index=row["eval_index"],
                         question=row["question"], gold_answer=row["gold_answer"]))
    for index, row in enumerate(rows):
        print(json.dumps(dict(**row, eval_index=index)))


if __name__ == "__main__":
    main()
