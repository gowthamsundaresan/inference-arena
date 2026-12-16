import json
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_swarm.config import Config
from agent_swarm.problem import resolve
from agent_swarm.publish import publish
from agent_swarm.store import Store

from inference_arena.frontier.engine import CPU, baseline


def main():
    config = Config.load(Path("configs/league.yaml"))
    problem = resolve(config.problem)
    assert config.standings == "run" and config.limits.turns == "unlimited"
    assert list(problem.problems) == list(CPU)
    before = Path("README.md").read_bytes()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = Store(root / "state.sqlite", config, problem, False)
        publish(store)
        snapshot = store.snapshot()
        assert snapshot["score"] == {k: baseline(k)[1] for k in CPU}
        assert not snapshot["totals"]["promotions"]
        assert not store.report.merges
        for _ in range(6):
            store.claim()
        assert set(store.snapshot()["assignments"].values()) == set(CPU)
        summary = json.loads((root / "report/report.json").read_text())
        assert len(summary["tasks"]) == 3
        assert (root / "report/results.svg").is_file()
        assert Path("README.md").read_bytes() == before
    print("Three CPU tasks and isolated reports verified.")


if __name__ == "__main__":
    main()
