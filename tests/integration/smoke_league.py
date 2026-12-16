import asyncio
import json
import shlex
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_swarm.config import Config, Submit
from agent_swarm.problem import resolve
from agent_swarm.publish import publish
from agent_swarm.store import Store
from agent_swarm.tools import Turn

from inference_arena.reporting.league import export


async def run(root):
    config = Config.load(Path("configs/league.yaml"))
    competitive = resolve(config.problem)
    assert config.standings == "run" and config.limits.turns == "unlimited"
    fresh = Store(root / "fresh/state.sqlite", config, competitive, False)
    publish(fresh)
    assert fresh.snapshot()["problems"]["burst"]["solved"]
    assert fresh.snapshot()["score"]["shift"]["on_time"] == 14201
    assert fresh.context(fresh.claim()["id"])["assignment"] != "burst"
    assert (root / "fresh/report/report.json").exists()
    assert not (root / "README.md").exists()
    config.problem = "inference-suite"
    readme = root / "README.md"
    readme.write_text("Intro\n## Simulated results\n\n## Run an experiment\nOutro\n")
    problem = resolve(config.problem)
    store = Store(root / "state.sqlite", config, problem, False, domain_root=root)
    publish(store)

    chart = root / "report/results.svg"
    log = root / "report/merges.md"
    assert "No swarm improvements" in log.read_text()

    async def play(agent):
        old = chart.read_bytes()
        actor, lease = agent["id"], agent["lease"]
        task = store.context(actor)["assignment"]
        script = Path("tasks", task, "solution/solve.sh").read_text()
        candidate = json.loads(shlex.split(script.splitlines()[-1])[1])
        await store.submit(
            actor,
            lease,
            Submit(kind="submit", candidate=candidate, hypothesis="Harbor reference"),
        )
        store.finish(actor, lease)
        publish(store)
        assert old != chart.read_bytes()
        last = store.snapshot()["report"]["merges"][-1]
        assert last["task"] == task and last["team"] == agent["team"]
        assert all(
            last[key] in log.read_text() for key in ["team", "task", "lift", "change"]
        )
        assert last["after"] in (root / "report/README.md").read_text()
        print(task, store.snapshot()["score"][task]["on_time"], flush=True)

    for _ in config.teams:
        agent, partner = store.claim(), store.claim()
        assert agent["team"] == partner["team"]
        store.finish(partner["id"], partner["lease"])
        await play(agent)
        reviewer = store.claim()
        assert reviewer["id"] == "supervisor"
        turn = Turn(store, reviewer, False)
        result = await turn.call(
            "tool_call", {"name": "search_coverage", "arguments": {}}
        )
        coverage = result["result"]["coverage"]
        assert (
            sum(row["distinct_trials"] for row in coverage.values())
            == store.snapshot()["totals"]["trials"]
        )
        assert all(row["search_space"] == 448 for row in coverage.values())
        store.finish("supervisor", reviewer["lease"])
    publish(store)
    assert store.snapshot()["totals"] == {"promotions": 5, "trials": 5}
    saved = subprocess.check_output(
        ["git", f"--git-dir={store.domain}/solutions.git", "show", "main:solution.json"]
    )
    assert json.loads(saved)["score"] == store.snapshot()["score"]
    resumed = Store(root / "state.sqlite", config, problem, False, domain_root=root)
    original = log.read_text()
    publish(resumed)
    assert log.read_text() == original and len(resumed.report.merges) == 5
    assert (
        readme.read_text()
        == "Intro\n## Simulated results\n\n## Run an experiment\nOutro\n"
    )
    export(root, resumed.report)
    assert readme.read_text().startswith("Intro\n") and readme.read_text().endswith(
        "Outro\n"
    )
    with resumed.transaction() as db:
        db.execute("UPDATE agents SET due=0 WHERE team IS NOT NULL")
    next_agent = resumed.claim()
    target = resumed.context(next_agent["id"])["assignment"]
    other = resumed.snapshot()["problems"][target]
    assert not other["solved"] and other["leader"].split("/")[0] != next_agent["team"]
    print("Five promotions persisted. A challenger was assigned after restart.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        asyncio.run(run(Path(tmp)))
