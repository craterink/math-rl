import unittest

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.data.splitting import split_problems, validate_disjoint


def grouped_problems() -> list[FreeResponseProblem]:
    return [
        FreeResponseProblem(eval_index=i, question=f"Question {i}", gold_answer="x", group_id=str(i // 4))
        for i in range(64)
    ]


class SplitTests(unittest.TestCase):
    def test_group_holdout(self):
        rows = grouped_problems()
        for n in (15, 16):
            train, held = split_problems(rows, eval_examples=n, seed=42)
            self.assertEqual((len(train), len(held)), (48, n))
            self.assertEqual(len({r.group_id for r in held}), 4)
            self.assertEqual((train, held), split_problems(rows, eval_examples=n, seed=42))
            validate_disjoint(train, held)
        self.assertEqual(rows[0].eval_index, 0)

    def test_duplicates(self):
        rows = [FreeResponseProblem(eval_index=i, question=q, gold_answer="x") for i, q in enumerate("aabb")]
        train, held = split_problems(rows, eval_examples=1, seed=1)
        self.assertEqual(len(train), 2)
        self.assertTrue(all(r.question != held[0].question for r in train))
        with self.assertRaises(ValueError):
            split_problems(rows, eval_examples=3, seed=1)

    def test_external_overlap(self):
        rows = grouped_problems()
        with self.assertRaises(ValueError):
            split_problems(rows[:1], evaluation=[rows[4], rows[1]], eval_examples=1, seed=1)
        with self.assertRaises(ValueError):
            validate_disjoint(rows[:1], rows[1:2])
        train, held = split_problems(rows[:4], evaluation=rows[4:], eval_examples=4, seed=1)
        self.assertEqual((len(train), len(held)), (4, 4))
