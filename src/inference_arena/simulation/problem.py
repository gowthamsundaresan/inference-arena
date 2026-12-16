import hashlib
import json
import math
import os

from agent_swarm.problem import Baseline, Problem, ProblemTool
from agent_swarm.reporting import Presentation
from agent_swarm.suite import Suite
from pydantic import BaseModel, ConfigDict

from ..workload import MIXES, PROFILES
from .blis import OPTIONS, binary, simulate, validate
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
    def __init__(self, profile=None, *, competitive=False):
        self.profile = profile or os.environ.get("ARENA_PROFILE", "burst")
        self.base = reference(self.profile, competitive=competitive)
        self.tested = self.base.pop("tested", [])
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

    def search_space_size(self):
        return math.prod(map(len, OPTIONS.values()))

    def presentation(self):
        return Presentation(
            title=self.profile.replace("-", " ").capitalize(),
            description=MIXES[self.profile]
            + " BLIS simulation of Llama 3.1 8B on an H100. Both first-token and generation deadlines count.",
            metric="On time",
            unit="%",
            precision=3,
            value=lambda score: 100 * score["on_time"] / score["offered"],
        )

    def describe_change(self, previous, candidate):
        validate(previous)
        validate(candidate)
        fields = {
            "max_num_batched_tokens": ("Batch tokens", lambda n: f"{n:,}"),
            "max_num_seqs": ("Concurrent sequences", str),
            "gpu_memory_utilization": ("GPU memory", lambda n: f"{n:.0%}"),
            "enable_prefix_caching": ("Prefix caching", lambda b: "on" if b else "off"),
        }
        return " · ".join(
            f"{label} {fmt(previous[k])} → {fmt(candidate[k])}"
            for k, (label, fmt) in fields.items()
            if previous[k] != candidate[k]
        )

    def baseline(self):
        return Baseline(dict(self.base["settings"]), metrics(self.base))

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
        if self.tested:
            yield ProblemTool(
                "comparison",
                "See settings already tested during baseline tuning and their on-time counts.",
                Inspect,
                lambda _: self.tested,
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


class League(Suite):
    def __init__(self, *, competitive=False):
        super().__init__(
            {
                name: SimulationProblem(name, competitive=competitive)
                for name in PROFILES
            }
        )

    def write_run_report(self, report, directory):
        from ..reporting.league import export_run

        export_run(directory, report)


class CompetitiveLeague(League):
    def __init__(self):
        super().__init__(competitive=True)
