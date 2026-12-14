"""Write the same 100 GSM8K test questions for every model and thinking mode."""
import json
import random
from tinker_workflows.evaluation.benchmarks import load_benchmark

if __name__ == "__main__":
    for row in random.Random(20261213).sample(load_benchmark("gsm8k"), 100):
        print(json.dumps(row))
