import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from inference_arena.simulation.blis import DEFAULTS, command, write_inputs
from inference_arena.workload import trace


class Transfer(unittest.IsolatedAsyncioTestCase):
    def test_seed_controls_requests_and_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = next(trace("shift", 43))
            self.assertNotEqual(request, next(trace("shift", 42)))
            write_inputs(root, [request], DEFAULTS, seed=43)
            self.assertIn("workload_seed: 43", (root / "trace.yaml").read_text())
            self.assertEqual(command("blis", root, seed=43)[-2:], ["--seed", "43"])

    async def test_paired_score_and_mismatched_traces(self):
        pair = runpy.run_path("scripts/check-transfer.py")["pair"]
        base = dict(
            offered=100,
            good=95,
            trace_sha256="x",
            scenario_sha256="s",
            simulator="test",
        )
        other = DEFAULTS | {"max_num_seqs": 512}
        replay = AsyncMock(
            side_effect=[base, base | {"good": 93}, base, base | {"trace_sha256": "y"}]
        )
        with patch.dict(pair.__globals__, simulate=replay):
            result = await pair("shift", DEFAULTS, other, 43)
            self.assertEqual(result["delta"], -2)
            with self.assertRaises(ValueError):
                await pair("shift", DEFAULTS, other, 44)
        self.assertEqual(
            [call.kwargs["seed"] for call in replay.await_args_list], [43, 43, 44, 44]
        )
