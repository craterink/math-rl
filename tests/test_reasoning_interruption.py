import unittest
from unittest.mock import Mock

from tinker_workflows.evaluation.experiments.task_difficulty.reasoning import ReasoningInterruption


class ReasoningInterruptionTest(unittest.TestCase):
    def test_model_template_framing(self):
        # Representative token framing from the experiment models' chat templates.
        cases = [
            ("Inkling", "<|message_model|><|content_thinking|>",
             r"<|end_message|><|message_model|><|content_text|>\boxed{", "<|end_message|>",
             ReasoningInterruption((200001, 200008), 200010, (200010, 200001, 200004, 59, 140698, 90), 200010)),
            ("Qwen", "", "\n</think>\n\n\\boxed{", "<|im_end|>",
             ReasoningInterruption((), 248069, (198, 248069, 271, 59, 76367, 90), 248046)),
            ("Nemotron", "", r"</think>\boxed{", "<|im_end|>",
             ReasoningInterruption((), 13, (13, 1092, 4873, 1286, 1123), 11)),
            ("GPT-OSS", "<|channel|>analysis<|message|>",
             r"<|end|><|start|>assistant<|channel|>final<|message|>\boxed{", "<|return|>",
             ReasoningInterruption((200005, 35644, 200008), 200007,
                                   (200007, 200006, 173781, 200005, 17196, 200008, 59, 172278, 90), 200002)),
            ("GLM", "", r"</think>\boxed{", "",
             ReasoningInterruption((), 154842, (154842, 59, 78439, 90), 154820)),
        ]
        for name, header, transition, end, expected in cases:
            with self.subTest(model=name):
                tokenizer = Mock()
                prompt = "Rendered question prompt"
                continued = prompt + header + "Example reasoning." + transition
                tokenizer.apply_chat_template.side_effect = [prompt, continued, continued + end]
                encoded = {
                    header: list(expected.thinking_header),
                    transition: list(expected.answer_header),
                    end: [expected.answer_stop_token] if end else [],
                }
                tokenizer.encode.side_effect = lambda text, **_: encoded[text]
                tokenizer.all_special_ids = [expected.answer_stop_token]
                tokenizer.added_tokens_decoder = {expected.thinking_stop_token: Mock()}
                tokenizer.eos_token_id = expected.answer_stop_token
                self.assertEqual(ReasoningInterruption.from_tokenizer(tokenizer, r"\boxed{"), expected)

    def test_extract_reasoning_and_reuse_exact_prefix(self):
        framing = ReasoningInterruption((1, 2), 3, (3, 4, 5), 6)
        thinking = [7, 8, 9]
        self.assertEqual(framing.extract_thinking_tokens([1, 2, *thinking, 3, 10]), thinking)
        self.assertEqual(framing.extract_thinking_tokens([1, 2, *thinking]), thinking)
        self.assertEqual(framing.construct_answer_prompt([11], thinking[:2]), [11, 1, 2, 7, 8, 3, 4, 5])
        with self.assertRaisesRegex(ValueError, "Expected a reasoning message"):
            framing.extract_thinking_tokens([0, 7, 8])

    def test_reuse_existing_separator(self):
        framing = ReasoningInterruption((), 3, (2, 3, 4, 5), 6)
        self.assertEqual(framing.construct_answer_prompt([1], [7, 2]), [1, 7, 2, 3, 4, 5])
        self.assertEqual(framing.construct_answer_prompt([1], [7]), [1, 7, 2, 3, 4, 5])

    def test_reject_template_that_drops_reasoning(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = ["prompt", "prompt answer", "prompt answer end"]
        with self.assertRaisesRegex(ValueError, "structured reasoning"):
            ReasoningInterruption.from_tokenizer(tokenizer, r"\boxed{")
