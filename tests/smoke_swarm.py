"""Check controller integration without starting model sessions or containers."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_swarm.config import Config, Submit
from agent_swarm.problem import resolve
from agent_swarm.publish import publish
from agent_swarm.store import Store

from inference_arena.harbor.bundle import build
from inference_arena.harbor.verify import grade
from inference_arena.workload import trace
from tests.fixtures import fixture


def main():
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        task = root / "task"
        build(fixture(root, list(trace("burst"))), task)
        table = json.loads((task / "tests/scores.json").read_text())
        config = Config.load(Path("configs/measured.yaml"))
        with patch.dict(os.environ, ARENA_TASK=str(task)):
            problem = resolve(config.problem)
            subprocess.run(["swarm", "check", "configs/measured.yaml"], check=True)
        config.supervisor = None
        store = Store(
            root / "state.sqlite",
            config,
            problem,
            False,
            domain_root=root / "solutions",
        )
        agent = store.claim()
        for choice in (0, 1, 0):
            store.act(
                agent["id"],
                Submit(kind="submit", hypothesis="Synthetic test", candidate=[choice]),
                agent["lease"],
            )
        publish(store)
        repo = store.domain / "solutions.git"
        data = json.loads(
            subprocess.check_output(
                ["git", f"--git-dir={repo}", "show", "main:solution.json"]
            )
        )
        if (
            data["candidate"] != [1]
            or data["score"] != 2
            or data["score"] / table["offered"] != grade(1, table)
        ):
            raise RuntimeError("The controller and Harbor verifier disagree")
        print("The controller and Harbor verifier agree on the synthetic winner.")


if __name__ == "__main__":
    main()
