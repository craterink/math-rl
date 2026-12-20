import unittest

from tinker_workflows.data.problem import FreeResponseProblem, ParsedFreeResponseAnswer, is_free_response_answer
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import MessageRenderer


class ProblemTests(unittest.TestCase):
    def test_problem_roundtrip(self):
        row = {"eval_index": 1, "question": "Q", "gold_answer": "1/2",
               "level": None, "custom": {"source": "example"}}
        problem = FreeResponseProblem.from_dict(row)
        self.assertIsInstance(problem, FreeResponseProblem)
        self.assertEqual(problem.question, "Q")
        self.assertEqual(problem.to_dict(), row)

    def test_free_response_grading(self):
        problem = FreeResponseProblem(eval_index=0, question="Q", gold_answer="1/2")
        renderer = MessageRenderer(BOXED)
        self.assertEqual(renderer.grade(problem, r"\boxed{0.5}"), ("0.5", True))
        self.assertEqual(renderer.grade(problem, "No answer"), (None, False))

    def test_parsed_free_response_answer(self):
        problem = FreeResponseProblem(eval_index=0, question="Q", gold_answer="1/2")
        answer = ParsedFreeResponseAnswer(kind="free_response", text="0.5")
        self.assertEqual(answer, {"kind": "free_response", "text": "0.5"})
        self.assertTrue(problem.grade(answer))
        self.assertTrue(is_free_response_answer(answer))
        self.assertFalse(is_free_response_answer(None))
        self.assertFalse(problem.grade(None))
