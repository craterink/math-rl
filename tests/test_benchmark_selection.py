import random
import unittest
from unittest.mock import call, patch

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.selection import BenchmarkSelection, load_benchmark_panel


class BenchmarkSelectionTest(unittest.TestCase):
    @patch("tinker_workflows.data.selection.load_benchmark")
    def test_sequential_subsamples_and_offsets(self, load):
        rows = [FreeResponseProblem(eval_index=i, question=f"Q{i}", gold_answer="4") for i in range(5)]
        load.return_value = rows
        selections = [
            BenchmarkSelection("math500", "L1", split="test", level=1, sample_size=2),
            BenchmarkSelection("math500", "L2", level=2, sample_size=2, index_offset=100),
            BenchmarkSelection("aime2026", "AIME", index_offset=6000),
        ]
        panel = list(load_benchmark_panel(selections, seed=94))
        rng = random.Random(94)
        expected = (
            [("L1", row.eval_index) for row in rng.sample(rows, 2)]
            + [("L2", row.eval_index + 100) for row in rng.sample(rows, 2)]
            + [("AIME", row.eval_index + 6000) for row in rows]
        )
        self.assertEqual([(label, row.eval_index) for label, row in panel], expected)
        self.assertEqual([row.eval_index for row in rows], list(range(5)))
        self.assertEqual(load.call_args_list, [
            call("math500", split="test", level=1, subjects=()),
            call("math500", split=None, level=2, subjects=()),
            call("aime2026", split=None, level=None, subjects=()),
        ])
