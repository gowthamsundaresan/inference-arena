import asyncio
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import aiohttp
from aiohttp import web
from hypothesis import given
from hypothesis import strategies as st

from inference_arena.measurement import replay
from inference_arena.measurement.replay import (
    digest,
    identity,
    load_reference,
    measure,
    prompt,
    reference,
    summary,
)
from inference_arena.workload import Request

ROW = Request(0, 0, 128, 4, None, 0, 42)


class Prompts(unittest.TestCase):
    @given(st.integers(1, 512), st.integers(1, 512), st.integers(0, 2**63 - 2))
    def test_exact_prefix(self, shared, unique, seed):
        a = replace(
            ROW,
            prefix_id="hot",
            prefix_tokens=shared,
            input_tokens=shared + unique,
            content_seed=seed,
        )
        ids = prompt(a)
        self.assertEqual(len(ids), a.input_tokens)
        self.assertEqual(ids, prompt(a))
        self.assertEqual(
            ids[:shared], prompt(replace(a, content_seed=seed + 1))[:shared]
        )
        self.assertTrue(all(256 <= i < 16000 for i in ids))


class Replay(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.mode = "normal"
        self.calls = []
        self.ready = asyncio.Event()
        app = web.Application()
        app.router.add_post("/v1/completions", self.server)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        self.addAsyncCleanup(runner.cleanup)
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
        self.client = aiohttp.ClientSession(read_bufsize=512 * 1024)
        self.addAsyncCleanup(self.client.close)
        self.ref = self.root / "reference.json"
        self.spec = identity([ROW], "burst", 42, "test", "pinned")

    async def server(self, request):
        body = await request.json()
        self.calls.append(body)
        mode = self.mode
        if mode == "busy":
            return web.Response(status=429)
        if mode == "slow":
            await asyncio.sleep(0.1)
            return web.Response(status=503)
        if mode == "overlap":
            if len(self.calls) == 2:
                self.ready.set()
            await asyncio.wait_for(self.ready.wait(), 1)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)

        def event(choice):
            return (
                b"data: "
                + json.dumps({"choices": [{"index": 0, **choice}]}).encode()
                + b"\r\n\r\n"
            )

        ids = body["prompt"] if mode != "prompt" else [0]
        part = event(
            {"prompt_token_ids": ids, "token_ids": [1, 2], "finish_reason": None}
        )
        await response.write(b": ping\n\n" + part[:7])
        await response.write(part[7:])
        if mode == "prompt":
            return response
        await asyncio.sleep(0.005)
        delta = {
            "wrong": [3, 99],
            "short": [3],
            "malformed": [3, True],
            "excess": [3, 4, 5],
        }.get(mode, [3, 4])
        await response.write(
            event(
                {
                    "token_ids": delta,
                    "finish_reason": "stop" if mode == "stop" else "length",
                }
            )
        )
        if mode != "cut":
            await response.write(b"data: [DONE]\n\n")
        return response

    async def run_case(self, mode, requests=None, capacity=4, timeout=2):
        self.mode = mode
        dest = self.root / mode
        dest.mkdir()
        requests = requests or [ROW]
        return await measure(
            self.client,
            self.url,
            self.spec,
            requests,
            [digest([1, 2, 3, 4])] * len(requests),
            dest,
            capacity,
            timeout,
        )

    async def test_reference_and_replay(self):
        await reference(self.client, self.url, self.spec, [ROW], self.ref, 1)
        self.assertEqual(
            load_reference(self.ref, self.spec, [ROW]), [digest([1, 2, 3, 4])]
        )
        with self.assertRaises(ValueError):
            load_reference(self.ref, self.spec | {"revision": "mismatch"}, [ROW])
        rows = await self.run_case("normal")
        self.assertEqual(summary([ROW], rows)["good"], 1)
        self.assertEqual(self.calls[0], self.calls[1])
        self.assertEqual(self.calls[0]["prompt"], prompt(ROW))
        self.assertTrue(self.calls[0]["return_token_ids"])
        self.assertTrue(self.calls[0]["ignore_eos"])
        self.assertFalse(self.calls[0]["add_special_tokens"])
        with self.assertRaises(FileExistsError):
            await reference(self.client, self.url, self.spec, [ROW], self.ref, 1)

    async def test_resume(self):
        rows = [ROW, replace(ROW, id=1, content_seed=56)]
        spec = identity(rows, "burst", 42, "test", "pinned")
        partial = self.root / "reference.json.partial"
        partial.write_text(
            json.dumps(spec) + "\n" + json.dumps([0, digest([1, 2, 3, 4])]) + "\n"
        )
        await reference(self.client, self.url, spec, rows, self.ref, 1)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0]["prompt"], prompt(rows[1]))
        self.assertFalse(partial.exists())

    async def test_cli_pipeline(self):
        dest = self.root / "measured"
        options = [
            "burst",
            "--model",
            "test",
            "--revision",
            "pinned",
            "--url",
            self.url,
        ]
        args = ["--reference", str(self.ref)]
        for mode, extra in [
            ("probe", []),
            ("reference", args),
            (
                "measure",
                [
                    *args,
                    "--hardware",
                    "fixture",
                    "--engine",
                    "fixture",
                    "--out",
                    str(dest),
                ],
            ),
        ]:
            with (
                patch("inference_arena.measurement.replay.trace", return_value=[ROW]),
                patch("sys.argv", ["replay.py", mode, *options, *extra]),
                redirect_stdout(io.StringIO()),
            ):
                await replay.main()
        record = json.loads((dest / "run.json").read_text())
        self.assertEqual(record["result"]["good"], 1)
        self.assertEqual(record["identity"], self.spec)
        self.assertEqual(len(self.calls), 4)

    async def test_bad_checkpoint(self):
        partial = self.root / "reference.json.partial"
        partial.write_text(
            json.dumps(self.spec) + "\n" + json.dumps([0, "broken"]) + "\n"
        )
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            await reference(self.client, self.url, self.spec, [ROW], self.ref, 1)
        self.assertFalse(self.ref.exists())
        self.assertFalse(self.calls)

    async def test_failures(self):
        for mode in (
            "short",
            "malformed",
            "excess",
            "cut",
            "stop",
            "prompt",
            "wrong",
            "busy",
            "slow",
        ):
            with self.subTest(mode=mode):
                rows = await self.run_case(mode, timeout=0.025 if mode == "slow" else 2)
                self.assertEqual(summary([ROW], rows)["good"], 0)
                self.assertEqual(
                    rows[0]["status"],
                    {"wrong": "ok", "busy": "rejected", "slow": "timeout"}.get(
                        mode, "error"
                    ),
                )
        self.mode = "cut"
        with self.assertRaises(ExceptionGroup):
            await reference(self.client, self.url, self.spec, [ROW], self.ref, 1)
        self.assertFalse(self.ref.exists())

    async def test_interleaving(self):
        reqs = [ROW, replace(ROW, id=1, arrival_us=20000, input_tokens=24576)]
        rows = await self.run_case("overlap", reqs)
        self.assertEqual(summary(reqs, rows)["good"], 2)
        by_id = {r["id"]: r for r in rows}
        self.assertLess(by_id[1]["sent_us"], by_id[0]["first_us"])
        self.assertGreaterEqual(by_id[1]["sent_us"], 20000)

    async def test_client_limits_abort(self):
        with self.assertRaises(ExceptionGroup) as raised:
            await self.run_case("capacity", [ROW, replace(ROW, id=1)], capacity=1)
        self.assertIsInstance(raised.exception.exceptions[0], RuntimeError)
