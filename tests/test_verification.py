import json
import os
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hypothesis import given
from hypothesis import strategies as st

from inference_arena.verification import checker, indices, ptx, runner


def result():
    return dict(
        build=dict(
            entry="attention",
            ptx_sha256=ptx.digest(b"data"),
            source_sha256=ptx.digest(b"source"),
            flags=[],
        ),
        ptx="data",
        timings=dict(cases=[dict(samples_ns=[[110] * 9, [100] * 9]) for _ in range(4)]),
    )


class Checks(unittest.TestCase):
    def test_artifacts(self):
        for file in ("attention.cu", "attention.ptx"):
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                record = result()
                ptx.save(folder, "source", b"data", record["build"])
                self.assertEqual(ptx.load(folder), (record["build"], b"data"))
                (folder / file).write_bytes(b"edited")
                with self.assertRaises(ValueError):
                    checker.signature(folder)

    def test_no_arbitrary_code(self):
        for tactic in ["sorry", "omega\n#eval IO.println 42", "admit", "exact ?_"]:
            with self.assertRaises(ValueError):
                checker.lemma("page", [tactic])
        for expr in [
            "True",
            "__import__('os')",
            "t / 16",
            "p ** 2",
            "p*h",
            "p % 0",
            "t//h",
            "t + lane\n#eval 1",
            "x",
            "2.0",
        ]:
            with self.assertRaises(ValueError):
                indices.translate(expr)
        for source in [None, "", "a\0", "é" * 32769]:
            with self.assertRaises(ValueError):
                ptx.validate_source(source)

    @given(st.integers(min_value=1, max_value=65536))
    def test_translate(self, k):
        self.assertEqual(indices.translate(f"p*{k}+t//{k}"), f"((p * {k}) + (t / {k}))")

    def test_lean_failure_and_scope(self):
        with (
            patch.object(checker, "project", return_value=Path.cwd()),
            patch.object(checker.subprocess, "run") as run,
        ):
            for code, log, ok in [
                (0, "'arena_page' depends on axioms: [sorryAx]", False),
                (0, "", False),
                (1, "'arena_page'", False),
                (0, "'arena_page' depends on axioms: [propext]", True),
            ]:
                run.return_value = CompletedProcess([], code, log, "")
                report = checker.lemma("page", ["omega"])
                self.assertEqual(report["passed"], ok)
                self.assertFalse(report["kernel_correctness"])

    def test_repeated_builds_and_manifest(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, ARENA_KERNEL_ROOT=tmp):
            folder = Path(tmp)
            data = result()
            score = runner.record(folder, "source", data)
            self.assertAlmostEqual(score["reward"], 1 - 1 / 1.1)
            key = score["build_id"]
            build = runner.artifact(key)
            data["timings"] = None
            self.assertEqual(runner.record(folder, "source", data)["reward"], 0)
            self.assertEqual(len(list(build.glob("trial-*.json"))), 2)
            data["build"]["flags"] = ["changed"]
            (build / "build.json").write_text(json.dumps(data["build"]))
            with self.assertRaises(ValueError):
                runner.artifact(key)

    def test_score_requires_thresholds_and_samples(self):
        with TemporaryDirectory() as tmp:
            for times in [[102, 102, 102, 102], [94, 150, 150, 150]]:
                record = result()
                for case, n in zip(record["timings"]["cases"], times, strict=True):
                    case["samples_ns"][0] = [n] * 9
                self.assertEqual(
                    runner.record(Path(tmp), "source", record)["reward"], 0
                )
            record = result()
            record["timings"]["cases"][0]["samples_ns"][0].pop()
            with self.assertRaises(ValueError):
                runner.record(Path(tmp), "source", record)
            with self.assertRaises(ValueError):
                runner.record(Path(tmp), "other", result())

    def test_worker_uses_dedicated_device_without_mounts(self):
        args = runner.command("example")
        for arg in (
            "--network=none",
            "--gpus=device=0",
            "--read-only",
            "--pull=never",
            "--entrypoint=python",
        ):
            self.assertIn(arg, args)
        self.assertTrue(
            set(args).isdisjoint({"--privileged", "--volume", "-v", "--mount"})
        )
