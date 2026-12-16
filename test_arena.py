import hashlib
import itertools
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from arena import HOUR, PROFILES, Request, encode, score, trace
from bundle import build
from verify import grade, verify


def success(r):
    first = r.arrival_us + (5_000_000 if r.input_tokens >= 8192 else 1_000_000)
    return {
        "id": r.id,
        "status": "ok",
        "first_us": first,
        "last_us": first + (r.output_tokens - 1) * 50_000,
        "quality_ok": True,
        "output_tokens": r.output_tokens,
    }


class Arena(unittest.TestCase):
    def setUp(self):
        self.rows = [
            Request(0, 0, 128, 64, None, 0, 1),
            Request(1, 100, 8192, 128, None, 0, 2),
        ]

    def test_arrivals(self):
        for profile in PROFILES:
            reqs = list(trace(profile))
            self.assertEqual(reqs, list(trace(profile)))
            self.assertNotEqual(reqs[0], next(trace(profile, 1)))
            self.assertTrue(
                all(
                    0 <= r.arrival_us < HOUR * 1_000_000 and i == r.id
                    for i, r in enumerate(reqs)
                )
            )
            self.assertTrue(
                all(a.arrival_us <= b.arrival_us for a, b in itertools.pairwise(reqs))
            )

    def test_drain(self):
        reqs = list(trace("cache-churn"))
        self.assertFalse(any(1800 <= r.arrival_us / 1e6 < 2100 for r in reqs))
        self.assertEqual(
            len({r.prefix_id for r in reqs if r.arrival_us < 900_000_000}), 4
        )

    def test_latency_boundaries(self):
        a, b = map(success, self.rows)
        self.assertEqual(score(self.rows, [b, a])["good"], 2)
        for key in ["first_us", "last_us", "output_tokens"]:
            self.assertEqual(score(self.rows, [a | {key: a[key] + 1}])["good"], 0)

    def test_denominator(self):
        a, b = map(success, self.rows)
        self.assertEqual(score(self.rows, [a])["missing"], 1)
        for others in [
            [],
            [b | {"quality_ok": False}],
            [{"id": 1, "status": "timeout"}],
            [{"id": 1, "status": "rejected"}],
        ]:
            self.assertEqual(score(self.rows, [a, *others])["fraction"], 0.5)

    def test_bad_evidence(self):
        a = success(self.rows[0])
        for rows in [
            [a, a],
            [a | {"id": True}],
            [a | {"id": 99}],
            [a | {"first_us": -1}],
            [a | {"last_us": a["first_us"]}],
        ]:
            with self.assertRaises(ValueError):
                score(self.rows, rows)

    def test_artifact(self):
        table = {"scores": [1, 1, 2], "offered": 2}
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "choice"
            for value in ["true", "1", "-1", "3", "2.0", '{"score":999}', "2" * 100]:
                f.write_text(value)
                self.assertEqual(verify(f, table), 0)
            f.write_text("2\n")
            self.assertEqual(verify(f, table), 1)
            alias = f.with_suffix(".link")
            alias.symlink_to(f)
            self.assertEqual(verify(alias, table), 0)

    def test_bundle(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("bundle.trace", return_value=self.rows),
        ):
            root = Path(tmp)
            data = fixture(root, self.rows)
            task = root / "task"
            build(data, task)
            table = json.loads((task / "tests/scores.json").read_text())
            self.assertEqual(grade(1, table), 1)
            self.assertEqual(grade(0, table), 0)
            (root / "tuned").write_text((root / "default").read_text())
            with self.assertRaisesRegex(ValueError, "No measured improvement"):
                build(data, root / "tie")
            meta = json.loads(data.read_text())
            meta["runs"][1]["trace_sha256"] = "wrong"
            data.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Mismatched trace"):
                build(data, root / "bad")


def fixture(root, rows):
    """Synthetic evidence for checking packaging only."""
    digest = hashlib.sha256(b"".join(map(encode, rows))).hexdigest()
    runs = []
    for i, name in enumerate(["default", "tuned"]):
        (root / name).write_text(
            "".join(json.dumps(success(r)) + "\n" for r in rows[: i + 1])
        )
        runs.append(
            {
                "trace_sha256": digest,
                "observations": name,
                "settings": {"max_num_seqs": 64} if i else {},
            }
        )
    manifest = root / "fixture.json"
    manifest.write_text(
        json.dumps(
            {
                "profile": "burst",
                "seed": 42,
                "model": "fixture",
                "engine": "fixture",
                "hardware": "fixture",
                "runs": runs,
            }
        )
    )
    return manifest
