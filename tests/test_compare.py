import json
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from inference_arena import MeasuredProblem
from inference_arena.harbor.bundle import build
from inference_arena.harbor.verify import grade
from inference_arena.measurement.compare import compare
from inference_arena.measurement.replay import digest, file_digest, identity, summary
from inference_arena.workload import Request
from tests.fixtures import success


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.requests = [Request(i, i * 1000, 128, 64, None, 0, i) for i in range(6)]
        self.spec = identity(self.requests, "burst", 42, "test", "pinned")
        self.hashes = [digest([r.id] * 64) for r in self.requests]
        self.reference = self.root / "ref"
        self.reference.write_text(
            json.dumps({"identity": self.spec, "hashes": self.hashes})
        )
        self.dest = self.root / "comparison"
        self.folders = []
        for module in (
            "inference_arena.measurement.compare",
            "inference_arena.harbor.bundle",
        ):
            self.enterContext(patch(f"{module}.trace", return_value=self.requests))
        self.add_runs({}, [1, 2, 3])

    def add_runs(self, settings, scores):
        for count in scores:
            number = len(self.folders)
            folder = self.root / f"run-{number}"
            folder.mkdir()
            rows = []
            for r in self.requests:
                row = success(r) if r.id < count else {"id": r.id, "status": "timeout"}
                row.update(
                    sent_us=r.arrival_us + number, output_sha256=self.hashes[r.id]
                )
                rows.append(row)
            path = folder / "observations.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            meta = {
                "identity": self.spec,
                "settings": settings,
                "hardware": "test",
                "engine": "v1",
                "reference_sha256": digest(self.hashes),
                "observations_sha256": file_digest(path),
                "result": summary(self.requests, rows),
            }
            (folder / "run.json").write_text(json.dumps(meta))
            self.folders.append(folder)

    def test_pipeline(self):
        self.add_runs({"max_num_seqs": 8}, [4, 5, 6])
        self.add_runs({"max_num_seqs": 16}, [2, 4, 5])
        report = compare(self.reference, self.folders, self.dest)
        self.assertEqual(sum(r["beats_defaults"] for r in report), 1)
        self.assertEqual(sum(r["included"] for r in report), 2)
        task = self.root / "task"
        build(self.dest / "manifest.json", task)
        with patch.dict(os.environ, ARENA_TASK=str(task)):
            problem = MeasuredProblem()
        self.assertEqual(problem.score(problem.baseline), 2)
        self.assertEqual(problem.score([1]), 5)
        self.assertNotIn("16}", problem.instruction)
        table = json.loads((task / "tests/scores.json").read_text())
        self.assertEqual(grade(1, table), problem.score([1]) / 6)
        for choice in [[True], [2], [-1], [0, 1], 1]:
            with self.assertRaises(ValueError):
                problem.score(choice)
        (self.folders[1] / "observations.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "changed"):
            build(self.dest / "manifest.json", self.root / "changed")

    def test_overlapping_repeats(self):
        self.add_runs({"max_num_seqs": 2}, [3, 4, 5])
        report = compare(self.reference, self.folders, self.dest)
        chart = ET.parse(self.dest / "results.svg")
        self.assertIn("Engine defaults", "".join(chart.getroot().itertext()))
        self.assertFalse(any(r["beats_defaults"] for r in report))
        self.assertFalse((self.dest / "manifest.json").exists())

    def test_reject_duplicate_runs(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            compare(self.reference, [*self.folders, *self.folders], self.dest)

    def test_reject_unmatched_hardware(self):
        path = self.folders[-1] / "run.json"
        path.write_text(
            json.dumps(json.loads(path.read_text()) | {"hardware": "different"})
        )
        with self.assertRaisesRegex(ValueError, "hardware"):
            compare(self.reference, self.folders, self.dest)

    def test_reject_different_reference(self):
        ref = json.loads(self.reference.read_text())
        ref["hashes"][0] = digest([123])
        self.reference.write_text(json.dumps(ref))
        with self.assertRaisesRegex(ValueError, "reference"):
            compare(self.reference, self.folders, self.dest)
