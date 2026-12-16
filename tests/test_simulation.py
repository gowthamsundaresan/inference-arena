import csv
import json
import runpy
import shlex
import tomllib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hypothesis import given
from hypothesis import strategies as st

from inference_arena.harbor.simulated import read_candidate, verify
from inference_arena.simulation.blis import (
    DEFAULTS,
    OPTIONS,
    scenario,
    summarize,
    validate,
    write_inputs,
)
from inference_arena.simulation.runner import reference
from inference_arena.workload import PROFILES, Request


class Simulation(unittest.TestCase):
    @given(st.fixed_dictionaries({k: st.sampled_from(v) for k, v in OPTIONS.items()}))
    def test_scenario(self, settings):
        text = scenario(settings)
        for key, value in settings.items():
            self.assertEqual(text.count(f"      {key}: {json.dumps(value)}\n"), 1)

    def test_reject_bad_settings(self):
        for config in [
            None,
            {},
            DEFAULTS | {"score": 1},
            DEFAULTS | {"enable_prefix_caching": 1},
            DEFAULTS | {"max_num_seqs": 8.0},
            DEFAULTS | {"gpu_memory_utilization": float("nan")},
        ]:
            with self.assertRaises(ValueError):
                validate(config)

    def test_cache_prefix_counted_once(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_inputs(root, [Request(3, 100, 8704, 128, "hot", 8192, 42)], DEFAULTS)
            with (root / "trace.csv").open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(
                (row["input_tokens"], row["prefix_length"], row["prefix_group"]),
                ("512", "8192", "hot"),
            )
            self.assertEqual(row["deadline_us"], "150000100")

    def test_every_request_must_have_one_outcome(self):
        requests = [Request(i, 10, 128, 3, None, 0, 42) for i in range(3)]
        rows = [
            dict(
                id=f"request_{r.id}",
                arrival_us=10,
                prompt_tokens=128,
                output_tokens=3,
                ttft_us=1_000_000,
                e2e_us=1_100_000,
                fate=fate,
            )
            for r, fate in zip(
                requests, ["completed", "timed_out", "dropped"], strict=True
            )
        ]

        def score(data):
            return summarize(
                "burst",
                DEFAULTS,
                requests,
                dict(
                    kind="Result",
                    schema_version=4,
                    engine={"kind": "vllm"},
                    request_rows=data,
                ),
            )

        self.assertEqual(score(rows)["good"], 1)
        self.assertEqual(score(rows)["offered"], 3)
        self.assertEqual(score(rows)["p99_first_ms"], 1000)
        rows[0]["e2e_us"] += 1
        self.assertEqual(score(rows)["good"], 0)
        for invalid in [
            rows[:-1],
            rows + rows[:1],
            [rows[0] | {"fate": "pending"}, *rows[1:]],
            [rows[0] | {"output_tokens": 2}, *rows[1:]],
        ]:
            with self.assertRaises(ValueError):
                score(invalid)

    def test_tasks_are_current(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runpy.run_path("scripts/render-tasks.py")["render"](root)
            self.assertEqual(
                {x.name for x in Path("tasks").iterdir() if x.is_dir()}, set(PROFILES)
            )
            for file in root.rglob("*"):
                if file.is_file():
                    self.assertEqual(
                        file.read_bytes(),
                        (Path("tasks") / file.relative_to(root)).read_bytes(),
                        str(file),
                    )
            for name in PROFILES:
                task = root / name
                meta = tomllib.loads((task / "task.toml").read_text())
                self.assertEqual(meta["verifier"]["environment_mode"], "separate")
                validate(
                    json.loads(
                        shlex.split(
                            (task / "solution/solve.sh").read_text().splitlines()[-1]
                        )[1]
                    )
                )

    def test_competitive_tasks_share_the_best_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            runpy.run_path("scripts/render-tasks.py")["render"](root, competitive=True)
            self.assertEqual(
                {x.name for x in root.iterdir()}, set(PROFILES) - {"burst"}
            )
            for name in PROFILES:
                base = reference(name, competitive=True)
                self.assertGreater(base["good"], reference(name)["good"])
                self.assertEqual(
                    base["good"], max(row["good"] for row in base["tested"])
                )
                if name == "burst":
                    self.assertEqual(base["good"], base["offered"])
                    continue
                task = root / name
                self.assertFalse((task / "solution").exists())
                self.assertIn("--competitive", (task / "tests/test.sh").read_text())
                self.assertIn(
                    json.dumps(base["settings"]), (task / "instruction.md").read_text()
                )

    def test_untrusted_files(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate"
            for value in [
                b"{}",
                b"a" * 4097,
                b'{"a":1,"a":2}',
                b'{"score":999}',
                b"\xff",
            ]:
                path.write_bytes(value)
                with self.assertRaises(ValueError):
                    read_candidate(path)
            link = Path(tmp) / "link"
            path.write_text(json.dumps(DEFAULTS))
            link.symlink_to(path)
            with self.assertRaises(OSError):
                read_candidate(link)


class Grading(unittest.IsolatedAsyncioTestCase):
    async def test_tuned_tie_earns_zero(self):
        base = reference("shift", competitive=True)
        with (
            TemporaryDirectory() as tmp,
            patch("inference_arena.harbor.simulated.simulate", return_value=base),
        ):
            root = Path(tmp)
            path = root / "candidate"
            path.write_text(json.dumps(base["settings"]))
            self.assertEqual(await verify("shift", path, root, competitive=True), 0)
            self.assertGreater(await verify("shift", path, root), 0)

    async def test_only_verified_strict_improvements_score(self):
        base = reference("burst")
        with (
            TemporaryDirectory() as tmp,
            patch("inference_arena.harbor.simulated.simulate") as sim,
            patch("inference_arena.harbor.simulated.reference", return_value=base),
        ):
            root = Path(tmp)
            path = root / "candidate"
            self.assertEqual(await verify("burst", path, root), 0)
            sim.assert_not_called()
            path.write_text(json.dumps(DEFAULTS))
            sim.return_value = base
            self.assertEqual(await verify("burst", path, root), 0)
            sim.return_value = base | {"good": base["good"] + 1}
            self.assertEqual(
                await verify("burst", path, root), (base["good"] + 1) / base["offered"]
            )
            sim.return_value = base | {"trace_sha256": "wrong"}
            with self.assertRaises(ValueError):
                await verify("burst", path, root)
