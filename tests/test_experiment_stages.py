import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

from tinker_workflows.experiments.results import ExperimentResult, load_results
from tinker_workflows.experiments.stages import ExperimentStage


class Sample(ExperimentResult):
    question_id: int
    value: int


class Grade(ExperimentResult):
    question_id: int
    correct: bool


class ExperimentStageTest(unittest.IsolatedAsyncioTestCase):
    async def test_composable_stages(self):
        async def sample(inputs: list[int], seed: int) -> list[Sample]:
            return [Sample(question_id=i, value=seed + i) for i in inputs]

        async def grade(inputs: list[Sample], _seed: int) -> list[Grade]:
            return [Grade(question_id=row.question_id, correct=row.value % 2 == 0) for row in inputs]

        sampling = ExperimentStage("sampling", Sample, sample)
        grading = ExperimentStage("grading", Grade, grade)
        with tempfile.TemporaryDirectory() as directory:
            traces = Path(directory) / "traces.jsonl"
            grades = Path(directory) / "grades.jsonl"
            await sampling.run([2, 1, 3], traces, seed=94, configuration={})
            results = await grading.run(load_results(traces, Sample), grades, seed=94, configuration={})

            self.assertEqual([row.question_id for row in results], [2, 1, 3])
            self.assertEqual(load_results(grades, Grade), results)

    async def test_failed_stage_does_not_publish_partial_results(self):
        fail = False

        async def evaluate(inputs: list[int], _seed: int) -> list[Sample]:
            results = []
            for index in inputs:
                if index == 2 and fail:
                    raise RuntimeError("temporary failure")
                results.append(Sample(question_id=index, value=index))
            return results

        stage = ExperimentStage("sampling", Sample, evaluate)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            original = await stage.run([1], path, seed=94, configuration={})
            fail = True
            with self.assertRaisesRegex(RuntimeError, "temporary failure"):
                await stage.run([1, 2], path, seed=94, configuration={})
            self.assertEqual(load_results(path, Sample), original)

    async def test_resources_span_a_complete_stage(self):
        events = []

        @asynccontextmanager
        async def resources():
            events.append("open")
            try:
                yield
            finally:
                events.append("close")

        async def evaluate(inputs: list[int], _seed: int) -> list[Sample]:
            events.extend(inputs)
            return [Sample(question_id=index, value=index) for index in inputs]

        stage = ExperimentStage("sampling", Sample, evaluate, resources)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "results.jsonl"
            await stage.run([1, 2], output, seed=94, configuration={})
        self.assertEqual(events, ["open", 1, 2, "close"])
