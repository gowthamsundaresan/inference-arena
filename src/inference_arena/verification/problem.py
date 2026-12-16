import json
import uuid
from typing import Literal

from agent_swarm.problem import Baseline, Problem, ProblemTool
from agent_swarm.reporting import Presentation
from pydantic import BaseModel, ConfigDict, Field

from ..frontier.papers import Search, search
from . import checker, ptx, runner
from .contract import ATTENTION, GPU_REWARD
from .indices import LAYOUT


class Inspect(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Lemma(Inspect):
    goal: Literal["page", "head", "offset", "combine"]
    tactics: list[str] = Field(min_length=1, max_length=8)


class Index(Inspect):
    expression: str = Field(min_length=1, max_length=256)


class Build(Inspect):
    build_id: str = Field(pattern="^[a-f0-9]{64}$")


class Read(Build):
    offset: int = Field(default=0, ge=0, le=ptx.MAX_PTX)


def read(args):
    build, data = ptx.load(runner.artifact(args.build_id))
    return dict(
        build=build,
        size=len(data),
        offset=args.offset,
        text=data[args.offset : args.offset + 8000].decode(errors="replace"),
    )


def audit(args):
    folder = runner.artifact(args.build_id)
    return store(checker.signature(folder), folder)


def store(result, folder=None):
    if folder is None:
        folder = runner.root() / "math"
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    (folder / f"check-{uuid.uuid4().hex}.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    return result


class KernelProblem(Problem):
    version = "paged-attention-v2"

    def describe(self):
        return (
            "Optimize paged decode attention. Read problem_contract. Submit only attention.cu via submit_files with empty parameters. "
            "Use problem_index and problem_lemma for math, problem_ptx and problem_signature for measured builds. Proof checks never earn performance points."
        )

    def presentation(self):
        return Presentation(
            title="Paged decode attention",
            description="GPU time saved against PyTorch SDPA including page gather, subject to accuracy and speed thresholds.",
            metric="Time saved",
            unit="%",
            value=lambda score: score["reward"] * 100,
        )

    def baseline(self):
        return Baseline({"parameters": {}, "files": {}}, {"reward": 0.0})

    def validate(self, candidate):
        if candidate == self.baseline().candidate:
            return
        if (
            not isinstance(candidate, dict)
            or set(candidate) != {"parameters", "files"}
            or candidate["parameters"] != {}
        ):
            raise ValueError("Use empty parameters and one file")
        files = candidate["files"]
        if not isinstance(files, dict) or set(files) != {"attention.cu"}:
            raise ValueError("Expected only attention.cu")
        ptx.validate_source(files["attention.cu"])

    async def evaluate(self, candidate):
        self.validate(candidate)
        if not candidate["files"]:
            return self.baseline().score
        return await runner.evaluate(candidate["files"]["attention.cu"])

    def compare(self, challenger, incumbent):
        return challenger["reward"] > incumbent["reward"]

    def tools(self):
        yield ProblemTool(
            "contract",
            "Read kernel inputs, timing rules, Lean goals, tactics and index syntax.",
            Inspect,
            lambda _: dict(
                instruction=ATTENTION.replace("/logs/artifacts/", "")
                + "\n"
                + GPU_REWARD,
                goals=checker.GOALS,
                tactics=checker.TACTICS,
                layout=LAYOUT,
            ),
            allow_supervisor=True,
        )
        yield ProblemTool(
            "index",
            "Check a proposed KV index against the layout for all admissible natural indices.",
            Index,
            lambda args: store(checker.index(args.expression)),
        )
        yield ProblemTool(
            "lemma",
            "Check a tactic sequence for a fixed math statement in Lean.",
            Lemma,
            lambda args: store(checker.lemma(args.goal, args.tactics)),
        )
        yield ProblemTool(
            "ptx",
            "Read up to 8000 bytes of a measured build by build_id and offset.",
            Read,
            read,
        )
        yield ProblemTool(
            "signature",
            "Decode a build with Lachesis and check argument widths only.",
            Build,
            audit,
        )
        yield ProblemTool(
            "papers",
            "Search arXiv for recent inference research by topic.",
            Search,
            search,
        )
