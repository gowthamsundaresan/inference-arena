import hashlib
import json
from functools import cache
from pathlib import Path

from . import routing, scheduling, speculation
from .policy import RULES, compile_policy

CPU = {"scheduling": scheduling, "kv-routing": routing, "speculation": speculation}
GPU = ("paged-attention", "moe-dispatch")
WINDOWS = {
    "train": tuple(range(2, 8)),
    "league": tuple(range(8, 16)),
    "transfer": tuple(range(1000, 1008)),
}


def score(name, candidate, split="league"):
    module = CPU[name]
    policy = compile_policy(module.FIELDS, candidate)
    results = list(module.replay(policy, WINDOWS[split]))
    good = [0, 0]
    offered = [0, 0]
    counts = []
    for window in results:
        counts.append(sum(ok for _, ok in window))
        for group, ok in window:
            good[group] += int(ok)
            offered[group] += 1
    denominator = good[0] * offered[1] + good[1] * offered[0]
    balanced = 2_000_000 * good[0] * good[1] // denominator if denominator else 0
    return dict(balanced_ppm=balanced, good=good, offered=offered, windows=counts)


@cache
def controls(name, split="league"):
    return {
        key: score(name, policy, split) for key, policy in CPU[name].CONTROLS.items()
    }


def baseline(name, split="league"):
    records = controls(name, split)
    best = max(records, key=lambda k: records[k]["balanced_ppm"])
    return CPU[name].CONTROLS[best].copy(), records[best]


def improves(result, incumbent):
    return result["balanced_ppm"] > incumbent["balanced_ppm"]


def describe(name):
    m = CPU[name]
    return " ".join(
        (
            m.SUMMARY,
            m.GUIDE,
            RULES,
            f"Fields and variables {json.dumps(m.FIELDS)}.",
            "Maximize the harmonic mean of on-time rates in the two groups. Each submission replays eight fixed windows on CPU. Timing is simulated. Ties lose.",
        )
    )


@cache
def version():
    base = Path(__file__).parent
    data = [
        base / f"{name}.py"
        for name in ("engine", "policy", "routing", "scheduling", "speculation")
    ]
    data.append(base / "data/drafts.json")
    return hashlib.sha256(b"".join(p.read_bytes() for p in data)).hexdigest()[:16]
