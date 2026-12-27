import json
import tempfile
import unittest
from pathlib import Path

from tinker_workflows.experiments.experiment import Prequels, ReproducibleExperiment
from tinker_workflows.experiments.results import ExperimentResult
from tinker_workflows.experiments.stages import ExperimentStage


class ExampleResult(ExperimentResult):
    value: int


class ExampleExperiment(ReproducibleExperiment[list[int], ExampleResult]):
    name = "example"
    result_type = ExampleResult

    async def execute(self, inputs: list[int], _seed: int) -> list[ExampleResult]:
        return [ExampleResult(value=item * 2) for item in inputs]

    @classmethod
    def generate_artifacts(cls, results: list[ExampleResult], output_dir: Path) -> None:
        (output_dir / "total.txt").write_text(str(sum(result.value for result in results)))


class ArtifactTest(unittest.IsolatedAsyncioTestCase):
    async def test_artifacts_from_fresh_and_saved_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            first = Path(directory) / "artifacts"
            second = Path(directory) / "reproduced"
            experiment = ExampleExperiment()
            await experiment.run([1, 2], path, seed=7, configuration={}, artifacts_dir=first)
            ExampleExperiment.generate_artifacts_from_file(path, second)
            self.assertEqual((first / "total.txt").read_text(), "6")
            self.assertEqual((second / "total.txt").read_text(), "6")

    async def test_prequel_loads_before_execute_and_records_source(self):
        sampling = ExperimentStage("sampling", ExampleResult, ExampleExperiment().execute)

        class Total(ReproducibleExperiment[Path, ExampleResult, list[ExampleResult]]):
            name = "total"
            result_type = ExampleResult

            def load_prequels(self, inputs: Path, prequels: Prequels) -> list[ExampleResult]:
                return prequels.load(sampling, inputs)

            async def execute(self, inputs: list[ExampleResult], seed: int) -> list[ExampleResult]:
                return [ExampleResult(value=sum(row.value for row in inputs))]

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "samples.jsonl"
            output = Path(directory) / "total.jsonl"
            with self.assertRaises(FileNotFoundError):
                await Total().run(source, output, seed=7, configuration={})
            source.write_text('{"value": "invalid"}')
            with self.assertRaises(ValueError):
                await Total().run(source, output, seed=7, configuration={})
            self.assertFalse(output.exists())

            await sampling.run([1, 2], source, seed=7, configuration={})
            results = await Total().run(source, output, seed=7, configuration={})
            self.assertEqual(results, [ExampleResult(value=6)])
            manifest = json.loads(output.with_suffix(".jsonl.manifest.json").read_text())
            self.assertEqual(manifest["configuration"]["prequels"], [{"stage": "sampling", "path": str(source)}])
