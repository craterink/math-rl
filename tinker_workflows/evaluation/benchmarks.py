"""Load standard math benchmarks into the local evaluator's row format."""

BENCHMARKS = ("gsm8k", "math500", "aime2025", "mathmist")


def load_benchmark(name, split=None, *, language=None):
    """Load a named split, defaulting to the published evaluation split."""
    from datasets import load_dataset

    if name == "mathmist":
        if split is not None:
            raise ValueError("MathMist publishes parallel corpora without a named split.")
        return load_mathmist(language or "english")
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


MATHMIST_LANGUAGES = (
    "amharic", "arabic", "bangla", "english", "finnish", "french", "gujarati",
    "hausa", "kazakh", "lithuanian", "persian", "swahili", "turkish",
)


def load_mathmist(language):
    """Read aligned translations of questions with scalar numerical reference answers."""
    import json
    import re
    from urllib.request import urlopen

    revision = "2b82835a9c986217ecec6d87bd04cf163056c03b"
    root = f"https://raw.githubusercontent.com/mahbubhimel/MathMist/{revision}/Data/Translation%20Data"

    def read(lang):
        with urlopen(f"{root}/{lang.title()}_Final_Corpus.jsonl", timeout=60) as response:
            return [json.loads(line) for line in response if line.strip()]

    if language not in MATHMIST_LANGUAGES:
        raise ValueError(f"Unknown MathMist language: {language}")
    reference = read("english")
    translated = reference if language == "english" else read(language)
    rows = []
    for index, (ref, row) in enumerate(zip(reference, translated, strict=True)):
        if ref["Example Number"] != row["Example Number"]:
            raise ValueError(f"MathMist translation mismatch at row {index}")
        answer = str(ref["Exact Answer"]).strip().strip("$").strip()
        if (ref["Answer Type"] == "Numerical" and ref["Evaluation Method"] == "Numerical Match"
                and re.fullmatch(r"[+-]?[0-9]+(?:\.[0-9]+)?", answer)):
            rows.append(dict(eval_index=index, language=language, question=row["Question"], gold_answer=answer))
    return rows
