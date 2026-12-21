import unittest
from unittest.mock import Mock

from tinker_workflows.data.problem import FreeResponseProblem
from tinker_workflows.evaluation.formatting import BOXED
from tinker_workflows.evaluation.rendering import MessageRenderer
from tinker_workflows.training.evaluation import PolicyEvaluator


class PolicyPrefillTest(unittest.TestCase):
    def test_prefill_continues_final_assistant_message(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "rendered prompt"
        tokenizer.encode.return_value = [1, 2, 3]
        renderer = MessageRenderer(BOXED)
        evaluator = PolicyEvaluator(renderer, tokenizer, tokenizer.decode)
        problem = FreeResponseProblem(eval_index=1, question="Q", gold_answer="4")
        messages = renderer.render(problem)

        self.assertEqual(evaluator.prompt(problem, assistant_prefix=r"\boxed{"), [1, 2, 3])
        tokenizer.apply_chat_template.assert_called_once_with(
            [*messages, {"role": "assistant", "content": r"\boxed{"}],
            tokenize=False, add_generation_prompt=False, continue_final_message=True,
        )
        tokenizer.encode.assert_called_once_with("rendered prompt", add_special_tokens=False)

        tokenizer.apply_chat_template.reset_mock()
        evaluator.prompt(problem)
        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=False, add_generation_prompt=True, continue_final_message=False,
        )
