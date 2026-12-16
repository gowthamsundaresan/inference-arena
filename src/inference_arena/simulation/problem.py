"""Optional Agent Swarm adapter. The simulator owns every experimental result."""

import hashlib
import json
import os

from agent_swarm.problem import Baseline, Problem, ProblemTool
from pydantic import BaseModel, ConfigDict

from .blis import DEFAULTS, OPTIONS, binary, simulate, validate
from .runner import PROTOCOL, description, reference


class Inspect(BaseModel):
    model_config = ConfigDict(extra="forbid")


def metrics(row):
    return {
        "on_time": row["good"],
        "offered": row["offered"],
        "timeouts": row["fates"].get("timed_out", 0),
        "cached_tokens": row["cached_tokens"],
        "preemptions": row["preemptions"],
        "first_token_p99_ms": row["p99_first_ms"],
    }


class SimulationProblem(Problem):
    def __init__(self, profile=None):
        self.profile = profile or os.environ.get("ARENA_PROFILE", "burst")
        self.base = reference(self.profile)
        binary()
        identity = json.dumps([self.base, OPTIONS], sort_keys=True).encode()
        self.version = (
            f"sim-{PROTOCOL}-{self.profile}-{hashlib.sha256(identity).hexdigest()[:16]}"
        )

    def describe(self):
        return (
            description(self.profile, self.base)
            + " Use submit with a complete candidate. Each submission runs a fresh simulation. Share actual results, avoiding duplicate trials."
        )

    def baseline(self):
        return Baseline(dict(DEFAULTS), metrics(self.base))

    def validate(self, candidate):
        validate(candidate)

    async def evaluate(self, candidate):
        result = await simulate(self.profile, candidate)
        if result["trace_sha256"] != self.base["trace_sha256"]:
            raise ValueError("Wrong simulated workload")
        return metrics(result)

    def compare(self, challenger, incumbent):
        return challenger["on_time"] > incumbent["on_time"]

    def solved(self, score):
        return score["on_time"] == score["offered"]

    def tools(self):
        yield ProblemTool(
            "workload",
            "Inspect the simulator baseline and allowable settings.",
            Inspect,
            lambda _: {"baseline": self.base, "options": OPTIONS},
            allow_supervisor=True,
        )
        if os.environ.get("ARENA_ARXIV") == "1":
            from .papers import Search, search

            yield ProblemTool(
                "papers",
                "Search recent arXiv abstracts on inference serving by public topic.",
                Search,
                search,
            )


def suite():
    from agent_swarm.suite import Suite

    from ..workload import PROFILES

    return Suite({name: SimulationProblem(name) for name in PROFILES})
