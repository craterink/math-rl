from unittest import TestCase
from unittest.mock import Mock

from tinker_workflows.evaluation.model_profiles import Kimi3Evaluator


class KimiPromptTest(TestCase):
    def test_instant_prefix_is_outside_the_thinking_channel(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = [[7], [8]]
        tokenizer.encode.return_value = [1, 2]
        evaluator = Kimi3Evaluator(Mock(), tokenizer, Mock(), {"reasoning_effort": "low"})
        self.assertEqual(evaluator.prompt(Mock()), [7])
        self.assertEqual(evaluator.prompt(Mock(), assistant_prefix=r"\boxed{"), [8, 1, 2])
        calls = tokenizer.apply_chat_template.call_args_list
        self.assertEqual([c.kwargs["thinking"] for c in calls], [True, False])
        self.assertTrue(all(c.kwargs["tokenize"] for c in calls))
        tokenizer.encode.assert_called_once_with(r"\boxed{", add_special_tokens=False)
