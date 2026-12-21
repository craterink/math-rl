"""Run offline with python -m unittest tinker_workflows.evaluation.test_openrouter."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx

from .evaluate import main, parse_args


class OpenRouterTest(unittest.IsolatedAsyncioTestCase):
    async def test_shared_runner(self):
        requests = []

        def complete(request):
            body = json.loads(request.content)
            requests.append(body)
            content = r"\boxed{4}" if body["seed"] == 10 else ""
            return httpx.Response(200, json={
                "model": "test/model", "provider": "mock",
                "choices": [{"message": {"content": content, "reasoning": r"\boxed{4}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 16, "completion_tokens": 8},
            })

        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "dataset.jsonl"
            output = Path(directory) / "results.jsonl"
            dataset.write_text(json.dumps({"eval_index": 0, "question": "2+2?", "gold_answer": "4"}))
            args = parse_args(["--backend", "openrouter", "--model", "test/model",
                               "--dataset", str(dataset), "--output", str(output), "--seed", "10",
                               "--samples-per-question", "2", "--pass-k", "1", "2"])
            mock = httpx.AsyncClient(transport=httpx.MockTransport(complete))
            stream = io.StringIO()
            with patch.dict("os.environ", OPENROUTER_API_KEY="test"), \
                 patch("httpx.AsyncClient", return_value=mock), redirect_stdout(stream):
                await main(args)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([row["correct"] for row in rows], [True, False])
        self.assertEqual([request["seed"] for request in requests], [10, 11])
        self.assertTrue(requests[0]["messages"][-1]["content"].startswith("2+2?"))
        self.assertEqual(requests[0]["provider"], {"require_parameters": True})
        self.assertNotIn("temperature", requests[0])
        self.assertEqual(rows[0]["provider"], "mock")
        self.assertEqual(rows[0]["reasoning"], r"\boxed{4}")
        self.assertEqual(rows[0]["requested_model"], "test/model")
        self.assertIn("pass@1: 50.00%", stream.getvalue())
        self.assertIn("pass@2: 100.00%", stream.getvalue())

    def test_tinker_defaults(self):
        args = parse_args(["--model", "Qwen/Qwen3.5-4B", "--benchmark", "gsm8k"])
        self.assertEqual((args.backend, args.temperature, args.top_p, args.top_k), ("tinker", 1., 1., -1))
