import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from tinker_workflows.experiments.results import ExperimentResult, load_results


class Score(ExperimentResult):
    correct: bool


class Likelihood(ExperimentResult):
    total_logprob: float


class ResultTest(unittest.TestCase):
    def test_typed_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            record = Score(case_id=1, correct=True)
            path.write_text(record.model_dump_json() + "\n")
            self.assertEqual(load_results(path, Score), [record])

            path.write_text('{"case_id":1,"correct":"yes"}\n')
            with self.assertRaises(ValidationError):
                load_results(path, Score)

            path.write_text((record.model_dump_json() + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "Duplicate case IDs"):
                load_results(path, Score)


    def test_invalid_values_are_rejected(self):
        with self.assertRaises(ValidationError):
            Likelihood(case_id=1, total_logprob=float("nan"))
        with self.assertRaises(ValidationError):
            Score.model_validate(Score.model_construct(case_id=1, correct="yes"))
