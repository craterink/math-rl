"""Load standard math benchmarks into the local evaluator's row format."""

BENCHMARKS = ("gsm8k", "math500", "aime2025")


def load_benchmark(name, split=None):
    """Load a named split, defaulting to the published evaluation split."""
    from datasets import load_dataset

    if name == "gsm8k":
        dataset = load_dataset(
            "openai/gsm8k", "main", split=split or "test",
            revision="740312add88f781978c0658806c59bc2815b9866",
        )
        return [
            dict(
                eval_index=index,
                question=row["question"],
                gold_answer=row["answer"].rsplit("####", 1)[1].strip(),
            )
            for index, row in enumerate(dataset)
        ]
    if name == "math500":
        dataset = load_dataset(
            "HuggingFaceH4/MATH-500", split=split or "test",
            revision="6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
        )
        return [
            dict(eval_index=index, source_id=row["unique_id"], question=row["problem"], gold_answer=row["answer"])
            for index, row in enumerate(dataset)
        ]
    if name == "aime2025":
        dataset = load_dataset(
            "MathArena/aime_2025", split=split or "train",
            revision="c94da77eb22bbd6439e62a323bec18493a421302",
        )
        return [
            dict(eval_index=row["problem_idx"], question=row["problem"], gold_answer=str(row["answer"]))
            for row in dataset
        ]
    raise ValueError(f"Unknown benchmark: {name}")
