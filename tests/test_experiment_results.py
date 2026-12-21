import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from tinker_workflows.experiments.results import ExperimentResult, load_results, save_results


class Score(ExperimentResult):
    correct: bool


class Likelihood(ExperimentResult):
    total_logprob: float


class ResultTest(unittest.TestCase):
    def test_typed_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            records = [Score(correct=True), Score(correct=True)]
            self.assertEqual(save_results(path, Score, records), records)
            self.assertEqual(load_results(path, Score), records)

            save_results(path, Score, [Score(correct=False)])
            self.assertEqual(load_results(path, Score), [Score(correct=False)])

            with self.assertRaises(ValidationError):
                save_results(path, Score, [Score.model_construct(correct="yes")])
            self.assertEqual(load_results(path, Score), [Score(correct=False)])

    def test_invalid_values_are_rejected(self):
        with self.assertRaises(ValidationError):
            Likelihood(total_logprob=float("nan"))
