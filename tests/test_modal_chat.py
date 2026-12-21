from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from tinker_workflows.evaluation.modal_chat import modal_chat_session, response_parts
from tinker_workflows.training.backend import Rollout, SamplingParams


class ChatTests(unittest.IsolatedAsyncioTestCase):
    def test_reasoning(self):
        tokenizer = Mock(response_template=None)
        tokenizer.decode.return_value = "<think>steps</think> answer"
        self.assertEqual(response_parts(tokenizer, [], []), ("answer", "steps"))
        tokenizer.decode.return_value = "<think>truncated"
        self.assertEqual(response_parts(tokenizer, [], []), ("", "truncated"))

    @patch("tinker_workflows.evaluation.modal_chat.ModalManagedBackend.sampling")
    @patch("tinker_workflows.evaluation.modal_chat.AutoTokenizer.from_pretrained")
    async def test_checkpoint(self, load, sampling):
        args = SimpleNamespace(model=None, checkpoint="modal://math-rl-adapters/run/best", thinking="off",
                               max_tokens=16, temperature=0.5, top_k=2, top_p=0.9)
        sampler = sampling.return_value.open.return_value.__aenter__.return_value
        sampler.model = "tiny"
        sampler.sample_one = AsyncMock(return_value=Rollout([3], [-1.], "stop"))
        tokenizer = load.return_value
        tokenizer.encode.return_value = [1, 2]
        tokenizer.parse_response.return_value = {"content": "ok", "reasoning_content": "steps"}
        async with modal_chat_session(args) as draw:
            result = await draw([], 4)
        load.assert_called_once_with("tiny")
        self.assertEqual((result["visible"], result["reasoning"], result["tokens"]), ("ok", "steps", 1))
        sampler.sample_one.assert_awaited_once_with([1, 2], SamplingParams(16, 0.5, seed=4, top_k=2, top_p=0.9))
