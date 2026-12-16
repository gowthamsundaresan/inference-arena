import argparse
import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, patch

from agent_swarm.config import Config
from agent_swarm.problem import checked_baseline, improves, registered_tools, resolve
from agent_swarm.store import Store
from agent_swarm.tools import Turn
from pydantic import ValidationError


async def exercise(store, lean):
    workers = [store.claim() for _ in range(4)]
    verifier = next(
        a for a in workers if a and a["role"] == "FormalVerificationEngineer"
    )
    turn = Turn(store, verifier, False)
    spec = await turn.call("tool_call", dict(name="problem_contract", arguments={}))
    assert "offset" in spec["result"]["goals"]
    if lean:
        for divisor, expected in [(4, True), (2, False)]:
            expr = f"p*2048 + (t%16)*128 + (h//{divisor})*64 + lane"
            reply = await turn.call(
                "tool_call", dict(name="problem_index", arguments=dict(expression=expr))
            )
            assert reply["result"]["passed"] is expected
            assert not reply["result"]["kernel_correctness"]
        assert len(list((store.path.parent / "math").glob("check-*.json"))) == 2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lean", action="store_true")
    args = parser.parse_args()
    config = Config.load(Path("configs/kernels.yaml"))
    problem = resolve(config.problem)
    assert {m.role for m in config.teams[0].members} == {
        "FormalVerificationEngineer",
        "CUDAEngineer",
        "InferenceEngineer",
    }
    _, baseline = checked_baseline(problem)
    assert not improves(problem, dict(reward=0.0, passed=True), baseline)
    assert improves(problem, dict(reward=0.1), baseline)
    assert not improves(problem, dict(reward=0.1), dict(reward=0.1))
    with TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "state.sqlite", config, problem, False)
        with patch.dict(os.environ, ARENA_KERNEL_ROOT=tmp):
            asyncio.run(exercise(store, args.lean))
        assert store.snapshot()["score"] == baseline
    tools = registered_tools(problem)
    assert set(tools) == {"contract", "index", "lemma", "signature", "ptx", "papers"}
    try:
        tools["ptx"].arguments.model_validate(dict(build_id="../other"))
    except ValidationError:
        pass
    else:
        raise AssertionError("Invalid build id passed")
    with patch(
        "inference_arena.verification.runner.evaluate",
        new_callable=AsyncMock,
        return_value=dict(reward=0.1),
    ) as worker:
        result = asyncio.run(
            problem.evaluate(dict(parameters={}, files={"attention.cu": "source"}))
        )
        assert result["reward"] == 0.1
        worker.assert_awaited_once_with("source")
        for files in [
            {"other": "source"},
            {"attention.cu": ""},
            {"attention.cu": "s", "extra": "s"},
        ]:
            try:
                problem.validate(dict(parameters={}, files=files))
            except ValueError:
                continue
            raise AssertionError("Invalid submission passed")
    print(
        "Three roles, isolated standings, proof tools and performance-only comparisons verified."
    )


if __name__ == "__main__":
    main()
