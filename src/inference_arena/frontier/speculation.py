import json
import random
from functools import cache
from pathlib import Path

TITLE = "Speculative decoding"
SUMMARY = "Allocate verification work per sequence as batch pressure and draft accuracy change."
FIELDS = {"depth": "batch acceptance streak previous emitted backlog"}
GUIDE = """Select integer draft depth 0..8 per stream on every step. batch is live sequence count, acceptance is a smoothed fraction of verified matches (initial 0.5), streak is the most recent accepted prefix length, previous is last depth, emitted is output length so far, backlog counts waiting streams. A mismatch emits the target correction. A fully accepted draft earns a target bonus when possible. All draft and verification work is charged. Score balances light and heavy arrival windows. Each stream has a 36 ms gap cap and a completion deadline of 8 ms per target token plus 65 ms including queueing. Model choices are fixed. Trace matches come from greedy SmolLM2 360M and 135M. Wall time is modeled."""
CONTROLS = {
    **{f"fixed-{n}": dict(depth=str(n)) for n in (0, 1, 2, 3, 4, 6, 8)},
    "load": dict(depth="4 if batch <= 4 else (2 if batch <= 12 else 0)"),
    "adaptive": dict(depth="min(6,acceptance*6) if batch < 16 else 0"),
}


@cache
def traces():
    data = json.loads(
        Path(__file__).with_name("data").joinpath("drafts.json").read_text()
    )
    rows = data["rows"]
    if len(rows) != 48 or any(
        not 1 <= len(r["matches"]) <= 96 or set(r["matches"]) - set("01") for r in rows
    ):
        raise ValueError("Invalid draft trace")
    return rows


def advance(bits, offset, depth):
    attempted = min(depth, len(bits) - offset)
    accepted = 0
    while accepted < attempted and bits[offset + accepted] == "1":
        accepted += 1
    return min(len(bits), offset + accepted + 1), accepted, attempted


def window(policy, seed):
    rng = random.Random(seed)
    heavy = seed % 2
    rate = 0.028 if heavy else 0.009
    pool = [
        r
        for r in traces()
        if r["topic"] % 4 in ((3,) if seed >= 1000 else ((0,) if seed < 8 else (1, 2)))
    ]
    source = []
    arrival = 0
    for i in range(56):
        arrival += rng.expovariate(rate * (2 if 12 <= i < 35 else 0.7))
        group = ("code", "prose", "structured")[(i // 14 + seed) % 3]
        bits = rng.choice([r["matches"] for r in pool if r["group"] == group])
        source.append((arrival, bits))
    active = []
    results = []
    now = 0
    index = 0
    while index < len(source) or active:
        if not active:
            now = max(now, source[index][0])
        while len(active) < 24 and index < len(source) and source[index][0] <= now:
            at, bits = source[index]
            active.append(
                dict(
                    at=at,
                    bits=bits,
                    emitted=0,
                    streak=0,
                    acceptance=0.5,
                    previous=0,
                    worst=0,
                )
            )
            index += 1
        backlog = sum(at <= now for at, _ in source[index:])
        steps = []
        for r in active:
            d = max(
                0,
                min(
                    8, int(policy["depth"](dict(r, batch=len(active), backlog=backlog)))
                ),
            )
            steps.append(advance(r["bits"], r["emitted"], d))
        proposed = [x[2] for x in steps]
        elapsed = (
            6.8
            + 0.21 * len(active)
            + 1.08 * max(proposed)
            + 0.155 * sum(proposed)
            + 0.013 * sum(proposed) ** 1.4
        )
        now += elapsed
        keep = []
        for r, (pos, accepted, attempted) in zip(active, steps, strict=True):
            if r["emitted"]:
                r["worst"] = max(r["worst"], elapsed)
            if attempted:
                checked = min(attempted, accepted + 1)
                r["acceptance"] = (4 * r["acceptance"] + accepted) / (4 + checked)
            r.update(emitted=pos, previous=attempted, streak=accepted)
            if pos == len(r["bits"]):
                results.append(
                    (heavy, now - r["at"] <= 65 + 8 * pos and r["worst"] <= 36)
                )
            else:
                keep.append(r)
        active = keep
    return results


def replay(policy, seeds):
    for seed in seeds:
        yield window(policy, seed)
