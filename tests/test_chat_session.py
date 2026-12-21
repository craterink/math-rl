import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from tinker_workflows.evaluation.evaluate import chat_session


class SessionTests(unittest.IsolatedAsyncioTestCase):
    @patch.dict("os.environ", {"TINKER_API_KEY": "test"})
    async def test_tinker_generation(self):
        args = SimpleNamespace(model="base", checkpoint="checkpoint", thinking="off",
                               max_tokens=16, temperature=0.5, top_k=2, top_p=0.9)
        with patch("tinker_workflows.evaluation.evaluate.complete", new_callable=AsyncMock) as complete:
            async with chat_session(args) as draw:
                await draw([], 3)
            self.assertEqual(complete.await_args.args[1:], ("checkpoint", []))
            self.assertEqual(complete.await_args.kwargs["seed"], 3)
            self.assertEqual(complete.await_args.kwargs["top_k"], 2)
            self.assertIs(complete.await_args.kwargs["reasoning_effort"], False)
