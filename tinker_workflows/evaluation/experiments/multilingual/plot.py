"""Plot equal-length MathMist accuracy across model sizes."""
import argparse
import json
from pathlib import Path
from statistics import mean
import matplotlib.pyplot as plt
from tinker_workflows.evaluation.models import MODELS


def plot(data, output):
    records = [json.loads(line) for line in data.read_text().splitlines()]
    panel = {}
    for item in records:
        if len({r["prompt_tokens"] for r in item["rows"]}) != 1:
            raise ValueError("Unequal prompt lengths")
        for r in item["rows"]:
            group = panel.setdefault((item["model"],r["language"]), {})
            group[item["id"]] = r["correct"]
    ids = set(next(iter(panel.values())))
    if len(ids)!=12 or len(panel)!=16 or any(set(g)!=ids for g in panel.values()):
        raise ValueError("Incomplete paired panel")
    models = sorted({m for m,l in panel}, key=lambda m: MODELS[m][0])
    fig, ax = plt.subplots(figsize=(7,4.5),layout="constrained")
    for lang in ("english","french","hausa","amharic"):
        values=[mean(panel[m,lang].values()) for m in models]
        ax.plot([MODELS[m][0] for m in models],values,marker="o",label=lang.title())
        print(lang,[round(v*12) for v in values])
    ax.set(xscale="log",ylim=(-.04,1.04),xlabel="Qwen total parameters (billions)",
           ylabel="Fraction correct",title="MathMist at equal rendered prompt lengths")
    ax.legend()
    fig.savefig(output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    plot(args.data,args.output)
