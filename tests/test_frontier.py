import json
import runpy
import sys
import tomllib
import unittest
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import given
from hypothesis import strategies as st

from inference_arena.frontier.engine import (
    CPU,
    WINDOWS,
    baseline,
    controls,
    improves,
    score,
)
from inference_arena.frontier.gpu import (
    DEVICES,
    DISPATCH,
    PLACEMENTS,
    plan,
    require_devices,
)
from inference_arena.frontier.policy import compile_policy, expression
from inference_arena.frontier.routing import admit, prefix
from inference_arena.frontier.speculation import advance, traces
from inference_arena.harbor.frontier import verify


class Frontier(unittest.TestCase):
    def test_artifacts_match_renderer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runpy.run_path("scripts/render-tasks.py")["render"](root)
            for path in root.rglob("*"):
                if path.is_file():
                    self.assertEqual(
                        path.read_bytes(),
                        (Path("tasks") / path.relative_to(root)).read_bytes(),
                    )
            self.assertEqual(
                {p.name for p in Path("tasks").iterdir() if p.is_dir()},
                set(CPU) | set(DEVICES),
            )
            for path in root.iterdir():
                data = tomllib.loads((path / "task.toml").read_text())
                self.assertEqual(data["environment"]["gpus"], DEVICES.get(path.name, 0))
                self.assertEqual(data["verifier"]["environment_mode"], "separate")
                self.assertFalse((Path("tasks") / path.name / "solution").exists())

    def test_no_candidate_code_or_side_channels(self):
        for value in (
            "__import__('os')",
            "x.__class__",
            "x[0]",
            "True",
            "1e400",
            "9" * 317,
            "2**50",
            "f(x)",
            "future",
            "x+" * 100 + "1",
            {},
            None,
        ):
            with self.assertRaises(ValueError):
                expression(value, ["x"])
        self.assertEqual(expression("1/x if x < 5 else abs(x)", ["x"])({"x": 0}), 0)
        self.assertEqual(expression("x*x", ["x"])({"x": 1e9}), 1e9)
        with self.assertRaises(ValueError):
            compile_policy({"priority": "x"}, {"priority": "x", "score": 100})

    @given(st.text(alphabet="01", min_size=1, max_size=96), st.integers(0, 8))
    def test_verified_tokens_conserve_target(self, bits, depth):
        pos = 0
        while pos < len(bits):
            end, n, attempts = advance(bits, pos, depth)
            self.assertTrue(pos < end <= len(bits))
            self.assertLessEqual(n, attempts)
            self.assertEqual(bits[pos : pos + n], "1" * n)
            if n < attempts:
                self.assertEqual(bits[pos + n], "0")
            self.assertEqual(end, min(pos + n + 1, len(bits)))
            pos = end

    @given(st.integers(1, 16), st.lists(st.integers(0, 5), max_size=30))
    def test_eviction_preserves_prefixes(self, capacity, ids):
        cache = OrderedDict()
        for i in ids:
            keys = [0, i + 1, i + 7, i + 13]
            admit(cache, keys, capacity)
            self.assertLessEqual(len(cache), capacity)
            for key in cache:
                if key:
                    self.assertIn(0 if key <= 6 else key - 6, cache)
            self.assertEqual(prefix(cache, keys), min(4, capacity) * 512)

    def test_reference_is_replayed_and_ties_fail(self):
        for name in CPU:
            policy, record = baseline(name)
            self.assertEqual(record, score(name, policy))
            self.assertEqual(
                max(x["balanced_ppm"] for x in controls(name).values()),
                record["balanced_ppm"],
            )
            self.assertTrue(0 < record["balanced_ppm"] < 1_000_000)
            self.assertFalse(improves(record, record))
            self.assertEqual(sum(record["windows"]), sum(record["good"]))
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                path = folder / "candidate.json"
                path.write_text(json.dumps(policy))
                self.assertEqual(verify(name, folder, folder), 0)
                path.write_text('{"score":5,"score":6}')
                self.assertEqual(verify(name, folder, folder), 0)
                path.unlink()
                path.symlink_to(folder / "replay.json")
                self.assertEqual(verify(name, folder, folder), 0)

    def test_draft_trace_and_split_boundaries(self):
        self.assertEqual(len(traces()), 48)
        self.assertEqual(
            len(set().union(*WINDOWS.values())), sum(map(len, WINDOWS.values()))
        )
        for name in CPU:
            policy, _ = baseline(name)
            for split in ("train", "transfer"):
                self.assertEqual(
                    len(score(name, policy, split)["windows"]), len(WINDOWS[split])
                )

    def test_gpu_tasks_never_fall_back_to_cpu(self):
        with patch.dict(
            sys.modules,
            torch=SimpleNamespace(cuda=SimpleNamespace(device_count=lambda: 0)),
        ):
            for name in DEVICES:
                with self.assertRaises(RuntimeError):
                    require_devices(name)

    @given(st.lists(st.integers(0, 500), min_size=8, max_size=8))
    def test_fixed_routing(self, counts):
        for control in PLACEMENTS.values():
            jobs = plan(compile_policy(DISPATCH, control), counts)
            self.assertEqual(
                sorted(e for e, _ in jobs), [e for e, n in enumerate(counts) if n]
            )
            self.assertTrue(all(gpu in (0, 1) for _, gpu in jobs))
