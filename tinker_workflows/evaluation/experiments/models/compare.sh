#!/bin/sh
# Run from the repository root with the evaluation environment activated.
set -eu
out=${1:?supply a fresh output directory}
limit=${2:-12}
mkdir "$out"
python -m tinker_workflows.evaluation.experiments.models.gsm8k_sample > "$out/questions.jsonl"
for model in Qwen3.5-4B Qwen3.5-9B Qwen3.6-35B-A3B; do
    for mode in on off; do
        python -m tinker_workflows.evaluation.evaluate --model "Qwen/$model" \
            --thinking "$mode" --few-shot off --temperature 1 --seed 0 --top-p .95 --top-k 20 --max-tokens 32768 --limit "$limit" \
            --dataset "$out/questions.jsonl" --output "$out/$model-$mode.jsonl"
    done
done
