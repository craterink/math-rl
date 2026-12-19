import unittest
from unittest.mock import patch

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.benchmarks import BENCHMARKS, Benchmark, Problem, ValidationSplit
from tinker_workflows.data.splitting import validate_disjoint
from tinker_workflows.training.train import load_training_data, parse_args


def training(name, *options):
    return load_training_data(parse_args(["--model", "test", "--rank", "8", "--benchmark", name, *options]))


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.rows: list[Problem] = [
            FreeResponseProblem(eval_index=i, question=str(i), gold_answer="x", level=i % 3 + 1,
                    subject=str(i % 2), group_id=str(i // 2))
            for i in range(100)
        ]
        self.spec = Benchmark(
            "fixture", lambda split: self.rows, "train", supports_level=True, supports_subjects=True,
            validation=ValidationSplit(20),
        )

    def test_filter_after_partition(self):
        train = self.spec.load("train")
        validation = self.spec.load("validation")
        validate_disjoint(train, validation)
        self.assertEqual((len(train), len(validation)), (80, 20))
        for split, rows in [("train", train), ("validation", validation)]:
            self.assertEqual(self.spec.load(split, level=2, subjects=["1"]),
                             [r for r in rows if r.get("level") == 2 and r.get("subject") == "1"])
        self.assertEqual(self.rows[0]["eval_index"], 0)

    def test_membership_independent_of_seed_and_budget(self):
        with patch.dict(BENCHMARKS, fixture=self.spec):
            train, held = training("fixture", "--seed", "1")
            other, smaller = training("fixture", "--seed", "2", "--eval-examples", "5")
            self.assertNotEqual(train, other)
            self.assertCountEqual(train, other)
            self.assertEqual(held[:5], smaller)
            self.assertEqual(held, self.spec.load("validation")[:16])
            validate_disjoint(other, self.spec.load("validation"))
            with self.assertRaisesRegex(ValueError, "only 20"):
                training("fixture", "--eval-examples", "21")
            custom, custom_eval = training("fixture", "--ad-hoc-holdout")
            self.assertEqual(len(custom), 64)
            validate_disjoint(custom, custom_eval)

    def test_published_validation(self):
        sources = {"dev": self.rows[:70], "validation": self.rows[69:], "test": []}
        spec = Benchmark("fixture", sources.__getitem__, "test", published_splits=tuple(sources))
        with patch.dict(BENCHMARKS, fixture=spec):
            train, held = training("fixture")
            self.assertEqual(len(train), 68)
            validate_disjoint(train, sources["validation"])
            self.assertEqual(held, training("fixture", "--seed", "17")[1])
            self.assertEqual(spec.load(), [])
            self.assertEqual(spec.load("validation"), self.rows[69:])

    def test_no_implicit_test_training(self):
        with self.assertRaisesRegex(ValueError, "no training split"):
            training("gpqa_diamond")
        with self.assertRaises(ValueError):
            BENCHMARKS["gsm8k"].load("train[:100]")
        with self.assertRaises(ValueError):
            Benchmark("x", list, "train", validation=ValidationSplit(3),
                      published_splits=("train", "validation"))
