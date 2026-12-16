"""Generate offered requests and grade measurements from a trusted replay."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random

HOUR = 3600
DEFAULT_SEED = 42
# End time in seconds, arrivals per second, request mix.
PROFILES = {
    "burst": [
        (900, 4, "short"),
        (1200, 75, "short"),
        (1800, 1, "short"),
        (2700, 4, "short"),
        (3000, 75, "short"),
        (3600, 1, "short"),
    ],
    "long-tail": [(3600, 6, "tail")],
    "cache-churn": [
        (900, 5, "reuse"),
        (1800, 8, "churn"),
        (2100, 0, "idle"),
        (3000, 8, "churn"),
        (3600, 5, "reuse"),
    ],
    "long-decode": [
        (900, 2, "decode"),
        (1200, 10, "decode"),
        (2700, 2, "decode"),
        (3000, 10, "decode"),
        (3600, 2, "decode"),
    ],
    "shift": [(1200, 10, "short"), (2400, 3, "long"), (3600, 2, "decode")],
}


MIXES = {
    "burst": "Short prompts. Two five-minute bursts at 75 requests/s with quiet recovery intervals.",
    "long-tail": "6 requests/s. About 10% of inputs are 8192 to 24576 tokens, the rest 128 to 512.",
    "cache-churn": "Four hot 8192-token prefixes, then unique prefixes, five idle minutes, churn, then reuse.",
    "long-decode": "Short inputs and 1024 or 2048 output tokens. Two five-minute surges from 2 to 10 requests/s.",
    "shift": "Three 20-minute phases. Short prompts at 10/s, long inputs at 3/s, long outputs at 2/s.",
}


@dataclass(frozen=True)
class Request:
    id: int
    arrival_us: int
    input_tokens: int
    output_tokens: int
    prefix_id: str | None
    prefix_tokens: int
    content_seed: int


def trace(profile: str, seed: int = DEFAULT_SEED):
    """Use independent arrival and content streams. Clients never wait for a reply."""
    arrivals = Random(f"arrivals/{seed}")
    content = Random(f"content/{seed}")
    start = index = 0
    for end, rate, mix in PROFILES[profile]:
        t = float(start)
        start = end
        if not rate:
            continue
        while (t := t + arrivals.expovariate(rate)) < end:
            kind = mix
            if mix == "tail":
                kind = "long" if content.random() < 0.1 else "short"
            prefix, shared = None, 0
            if kind in {"reuse", "churn"}:
                prefix = (
                    f"hot-{content.randrange(4)}"
                    if kind == "reuse"
                    else f"unique-{index}"
                )
                shared = 8192
            prompt = (
                content.choice([8192, 16384, 24576])
                if kind == "long"
                else shared + content.choice([128, 256, 512])
            )
            output = (
                content.choice([1024, 2048])
                if kind == "decode"
                else content.choice([64, 128, 256])
            )
            yield Request(
                index,
                int(t * 1_000_000),
                prompt,
                output,
                prefix,
                shared,
                content.getrandbits(63),
            )
            index += 1


def encode(request):
    return (
        json.dumps(asdict(request), separators=(",", ":"), sort_keys=True) + "\n"
    ).encode()


def write_trace(profile, seed, path):
    digest = hashlib.sha256()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        for req in trace(profile, seed):
            line = encode(req)
            stream.write(line)
            digest.update(line)
    return digest.hexdigest()


def integer(value):
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative integer")
    return value


def on_time(request, first_us, end_us):
    """Both hardware and simulation count from the scheduled arrival."""
    limit = 5_000_000 if request.input_tokens >= 8192 else 1_000_000
    return first_us <= limit and end_us - first_us <= 50_000 * (
        request.output_tokens - 1
    )


def score(requests, observations):
    """Times are microseconds since the start of the replay, including queueing."""
    offered = {r.id: r for r in requests}
    if not offered:
        raise ValueError("The trace is empty")
    seen = set()
    good = 0
    for row in observations:
        rid = integer(row["id"])
        if rid not in offered or rid in seen:
            raise ValueError(f"Unknown or duplicate observation {rid}")
        seen.add(rid)
        r = offered[rid]
        if row["status"] in ("timeout", "error", "rejected"):
            continue
        if row["status"] != "ok":
            raise ValueError("Unknown observation status")
        first, last = integer(row["first_us"]), integer(row["last_us"])
        if not r.arrival_us <= first < last:
            raise ValueError("Impossible timestamps")
        if (
            row["quality_ok"] is not True
            or integer(row["output_tokens"]) != r.output_tokens
        ):
            continue
        if on_time(r, first - r.arrival_us, last - r.arrival_us):
            good += 1
    return {
        "good": good,
        "offered": len(offered),
        "missing": len(offered) - len(seen),
        "good_per_second": good / HOUR,
        "fraction": good / len(offered),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", type=Path, help="Create a new JSONL request file")
    group.add_argument("--score", type=Path, help="Grade trusted JSONL observations")
    args = parser.parse_args()
    if args.write:
        print(write_trace(args.profile, args.seed, args.write), args.write)
    else:
        with args.score.open() as stream:
            print(
                json.dumps(
                    score(trace(args.profile, args.seed), map(json.loads, stream)),
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
