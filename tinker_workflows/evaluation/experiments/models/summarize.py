"""Reduce paired rollout JSONL files to correctness and token measurements."""
import argparse
import csv
import json
from math import comb
from pathlib import Path
from statistics import mean

OUTPUT_USD_PER_MTOK = {"Qwen3.5-4B": .5, "Qwen3.5-9B": .807, "Qwen3.6-35B-A3B": 1.335}


def summarize(directory, destination, count=12, budget=32768):
    expected = None
    with destination.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model","gsm8k_test_index","on_correct","off_correct","on_tokens","off_tokens"])
        for model, rate in OUTPUT_USD_PER_MTOK.items():
            arms = []
            for mode in ("on","off"):
                path = directory / f"{model}-{mode}.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                arm = {r["eval_index"]: r for r in rows}
                if len(arm) != count or len(rows) != count or any(r["thinking_mode"] != mode for r in rows):
                    raise ValueError(f"Incomplete or mislabelled arm: {path}")
                if expected is None:
                    expected = set(arm)
                if set(arm) != expected:
                    raise ValueError("Question sets differ")
                arms.append(arm)
            on, off = arms
            gains = losses = 0
            for i in sorted(on):
                if (on[i]["question"],on[i]["gold_answer"]) != (off[i]["question"],off[i]["gold_answer"]):
                    raise ValueError("Mismatched problem")
                a,b = on[i]["correct"],off[i]["correct"]
                gains += a and not b
                losses += b and not a
                writer.writerow([model,i,int(a),int(b),on[i]["tokens"],off[i]["tokens"]])
            n = gains + losses
            p = min(1., 2 * sum(comb(n,k) for k in range(min(gains,losses)+1)) / 2**n)
            for mode, arm in zip(("on","off"), arms):
                tokens = [r["tokens"] for r in arm.values()]
                print(model, mode, sum(r["correct"] for r in arm.values()), round(mean(tokens)),
                      tokens.count(budget), round(sum(tokens)*rate/1e6,4))
            print("Paired gains, losses, exact two-sided McNemar p:", gains, losses, f"{p:.4g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--budget", type=int, default=32768)
    args = parser.parse_args()
    summarize(args.rollouts, args.output, args.count, args.budget)
