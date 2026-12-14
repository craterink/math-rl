"""Compare the same held-out problems across completed LoRA runs."""
import argparse
import json
from pathlib import Path
from statistics import median


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(directory):
    reference = None
    print("Arm | Updates | Median update s | Errors before → after | Short errors | Long errors | Capped")
    for path in sorted(directory.glob("*/config.json")):
        config = json.loads(path.read_text())
        run = path.parent
        metrics = read_rows(run / "metrics.jsonl")
        if not metrics or metrics[-1]["step"] != config["steps"]:
            print(f"{run.name} pending")
            continue
        rows = read_rows(run / "validation.jsonl")
        final = sorted((r for r in rows if r["step"] == config["steps"]),
                       key=lambda r: (r["prompt_tokens"], r["index"]))
        ids = [r["index"] for r in final]
        if len(ids) != config["eval_examples"] or (reference is not None and ids != reference):
            raise ValueError(f"Unmatched validation questions for {run.name}")
        reference = ids
        split = len(final) // 2
        times = [r["update_seconds"] for r in metrics if r.get("update_seconds") is not None]
        timing = f"{median(times):.2f}" if times else "—"
        before = sum(not r["correct"] for r in rows if r["step"] == 0)
        short = sum(not r["correct"] for r in final[:split])
        long = sum(not r["correct"] for r in final[split:])
        capped = sum(r["capped"] for r in final)
        print(f"{run.name} | {len(times)} | {timing} | {before} → {short + long}/{len(ids)} | "
              f"{short}/{split} | {long}/{len(ids)-split} | {capped}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
