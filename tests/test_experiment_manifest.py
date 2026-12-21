import json
import tempfile
import unittest
from pathlib import Path

from tinker_workflows.experiments.manifest import write_manifest
from tinker_workflows.experiments.results import ExperimentResult


class ManifestTest(unittest.TestCase):
    def test_write_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run" / "results.jsonl"
            configuration = {"model": "test", "max_tokens": 16}
            write_manifest(output, "sampling", ExperimentResult, seed=94, configuration=configuration)
            manifest = output.with_suffix(".jsonl.manifest.json")
            recorded = json.loads(manifest.read_text())
            self.assertEqual(recorded["configuration"], configuration)
            self.assertEqual(recorded["seed"], 94)
            self.assertEqual(recorded["result_schema"], ExperimentResult.model_json_schema())
