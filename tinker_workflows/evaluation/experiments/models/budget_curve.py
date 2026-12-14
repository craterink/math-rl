"""Score identical sampled trajectories at several output budgets."""
import argparse
import csv
import json
from pathlib import Path

from transformers import AutoTokenizer
from tinker_workflows.evaluation.protocol import grade_completion, grade_visible
from .summarize import OUTPUT_USD_PER_MTOK


def measure(directory, output):
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "mode", "test_index", "budget", "visible_box", "correct"])
        for model in OUTPUT_USD_PER_MTOK:
            tokenizer = AutoTokenizer.from_pretrained("Qwen/" + model)
            for mode in ("on", "off"):
                path = directory / f"{model}-{mode}.jsonl"
                for line in path.read_text().splitlines():
                    row = json.loads(line)
                    trajectory = row["response"]
                    if "reasoning" in row and mode == "on":
                        trajectory = row["reasoning"] + "</think>\n\n" + trajectory
                    ids = tokenizer.encode(trajectory, add_special_tokens=False)
                    # Decoded text can retokenize differently from the sampled IDs.
                    # Use original full text at the final budget.
                    for budget in (4096, 8192, 16384, 32768):
                        text = trajectory
                        if row["tokens"] > budget:
                            text = tokenizer.decode(ids[:budget], skip_special_tokens=False)
                        grade = grade_completion if mode == "on" else grade_visible
                        answer, correct = grade(text, row["gold_answer"])
                        if budget == 32768 and correct != row["correct"]:
                            raise ValueError("Full trajectory disagrees with original grade")
                        writer.writerow([model, mode, row["eval_index"], budget,
                                         int(answer is not None), int(correct)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.directory, args.output)
