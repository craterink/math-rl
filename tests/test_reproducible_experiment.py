import tempfile
import unittest
from pathlib import Path

from tinker_workflows.experiments.experiment import ReproducibleExperiment
from tinker_workflows.experiments.results import ExperimentResult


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
