import unittest

from tinker_workflows.training.backend import TinkerManagedBackend
from tinker_workflows.training.modal.backend import ModalManagedBackend
from tinker_workflows.training.train import parse_args, training_backend


class TrainingCliTests(unittest.TestCase):
    def test_select_backend(self):
        args = ["--model", "tiny", "--benchmark", "gsm8k", "--rank", "2"]
        self.assertIsInstance(training_backend(parse_args(args)), TinkerManagedBackend)
        args.extend(["--backend", "modal", "--loss", "ppo", "--concurrency", "4"])
        managed = training_backend(parse_args(args))
        self.assertIsInstance(managed, ModalManagedBackend)
        self.assertEqual(managed.concurrency, 4)
        with self.assertRaisesRegex(ValueError, "provenance"):
            training_backend(parse_args(args + ["--loss", "stable_reinforce"]))
