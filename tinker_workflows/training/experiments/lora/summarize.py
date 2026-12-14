"""Compare validation checkpoints at matched budgets, including in-progress runs."""
import argparse
import json
from pathlib import Path
from statistics import median


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def summarize(directory):
    reference = None
    print("Arm | Step | Updates | Median update s | Budget | Errors | Short | Long | Capped | Median first box Δ (paired n)")
    for path in sorted(directory.glob("*/config.json")):
        config = json.loads(path.read_text())
        run = path.parent
        if not (run / "validation.jsonl").exists():
            print(f"{run.name} pending")
            continue
        metrics = read_rows(run / "metrics.jsonl")
        rows = read_rows(run / "validation.jsonl")
        for budget in config.get("eval_budgets") or [config["max_tokens"]]:
            bucket = [r for r in rows if r.get("budget", config["max_tokens"]) == budget]
            baseline = {r["index"]: r.get("first_correct_box") for r in bucket if r["step"] == 0}
            for metric in metrics:
                if metric["eval_error"] is None:
                    continue
                step = metric["step"]
                current = sorted((r for r in bucket if r["step"] == step),
                                 key=lambda r: (r["prompt_tokens"], r["index"]))
                ids = [r["index"] for r in current]
                if len(ids) != config["eval_examples"] or (reference is not None and ids != reference):
                    raise ValueError(f"Unmatched validation questions for {run.name}")
                reference = ids
                split = len(ids) // 2
                times = [r["update_seconds"] for r in metrics if r["step"] <= step and r.get("update_seconds")]
                timing = f"{median(times):.2f}" if times else "—"
                short = sum(not r["correct"] for r in current[:split])
                long = sum(not r["correct"] for r in current[split:])
                capped = sum(r["capped"] for r in current)
                changes = [r["first_correct_box"] - baseline[r["index"]] for r in current
                           if r.get("first_correct_box") and baseline[r["index"]]]
                delta = f"{median(changes):+g} ({len(changes)})" if changes else "—"
                print(f"{run.name} | {step} | {len(times)} | {timing} | {budget} | "
                      f"{short + long}/{len(ids)} | {short}/{split} | {long}/{len(ids)-split} | {capped} | {delta}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)
