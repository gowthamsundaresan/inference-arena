import asyncio

from agent_swarm.problem import Baseline, Problem, ProblemTool
from agent_swarm.reporting import Presentation
from agent_swarm.suite import Suite
from pydantic import BaseModel, ConfigDict

from .engine import CPU, baseline, controls, describe, improves, score, version
from .papers import Search, search
from .policy import compile_policy


class Inspect(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Trial(Inspect):
    candidate: dict[str, str]


class PolicyProblem(Problem):
    def __init__(self, name):
        self.name = name
        self.module = CPU[name]
        self.version = f"policy-{version()}-{name}"

    def describe(self):
        return (
            describe(self.name)
            + " Use problem_controls to inspect baselines and problem_replay to test development windows. Submit a complete policy."
        )

    def presentation(self):
        return Presentation(
            title=self.module.TITLE,
            description=self.module.SUMMARY
            + " CPU model. Harmonic mean of group deadline hit rates.",
            metric="Balanced on time",
            unit="%",
            precision=4,
            value=lambda row: row["balanced_ppm"] / 10000,
        )

    def baseline(self):
        return Baseline(*baseline(self.name))

    def validate(self, candidate):
        compile_policy(self.module.FIELDS, candidate)

    async def evaluate(self, candidate):
        return await asyncio.to_thread(score, self.name, candidate)

    def compare(self, challenger, incumbent):
        return improves(challenger, incumbent)

    def solved(self, score):
        return score["balanced_ppm"] == 1_000_000

    def describe_change(self, previous, candidate):
        return " · ".join(
            f"{key} = {candidate[key]}"
            for key in sorted(candidate)
            if previous[key] != candidate[key]
        )[:280]

    def tools(self):
        async def replay(args):
            return await asyncio.to_thread(score, self.name, args.candidate, "train")

        yield ProblemTool(
            "controls",
            "Inspect the fixed comparison policies, scores, variables and cost model.",
            Inspect,
            lambda _: dict(
                instruction=describe(self.name),
                baselines=self.module.CONTROLS,
                league=controls(self.name),
                source=self.source(),
            ),
            allow_supervisor=True,
        )
        yield ProblemTool(
            "replay",
            "Test one expression policy on separate development traffic.",
            Trial,
            replay,
        )
        yield ProblemTool(
            "papers",
            "Search arXiv for recent inference research by topic.",
            Search,
            search,
        )

    def source(self):
        import inspect

        return inspect.getsource(self.module.window)


class League(Suite):
    def __init__(self):
        super().__init__({name: PolicyProblem(name) for name in CPU})

    def write_run_report(self, report, directory):
        from ..reporting.league import export_run

        export_run(directory, report)
