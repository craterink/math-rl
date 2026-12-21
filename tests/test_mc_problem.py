import unittest


class MCProblemTests(unittest.TestCase):
    def test_canonical_grading(self):
        from tinker_workflows.data.problem import FreeResponseProblem, MCProblem, is_choice_answer, is_free_response_answer

        mc = MCProblem(eval_index=0, question="Q", choices=["same", "same"], correct_choice_index=1)
        answer = {"kind": "multiple_choice", "index": 1}
        self.assertTrue(mc.grade(answer))
        self.assertTrue(is_choice_answer(answer))
        self.assertFalse(is_free_response_answer(answer))
        self.assertFalse(is_choice_answer(None))
        for answer in ({"kind": "multiple_choice", "index": 0}, {"kind": "free_response", "text": "B"}, None):
            self.assertFalse(mc.grade(answer))
        free = FreeResponseProblem(eval_index=1, question="Q", gold_answer="1/2")
        self.assertTrue(free.grade({"kind": "free_response", "text": "0.5"}))
        self.assertFalse(free.grade({"kind": "multiple_choice", "index": 1}))

    def test_concrete_mc_deserialization(self):
        from tinker_workflows.data.problem import MCProblem

        row = {"eval_index": 1, "question": "Q", "choices": ["a", "b"],
               "correct_choice_index": 1, "source_id": "example"}
        problem = MCProblem.from_dict(row)
        self.assertEqual(problem.get_correct_choice(), 1)
        self.assertEqual(problem.to_dict(), row)
        with self.assertRaises(ValueError):
            MCProblem.from_dict(dict(row, gold_answer="B"))

    def test_permutation(self):
        from tinker_workflows.data.problem import MCProblem

        problem = MCProblem(eval_index=0, question="Q", choices=["same", "same", "other"],
                            correct_choice_index=1)
        moved = problem.permute_choices([1, 2, 0])
        self.assertEqual(moved.correct_choice_index, 0)
        self.assertEqual(problem.correct_choice_index, 1)
        with self.assertRaises(ValueError):
            problem.permute_choices([1, 1, 2])
