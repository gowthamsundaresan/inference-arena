import argparse
import hashlib
import json
from pathlib import Path

from ..workload import MIXES, PROFILES, encode, trace
from .blis import DEFAULTS, OPTIONS, PIN, TEMPLATE, simulate, validate

BASELINES = Path(__file__).with_name("baselines")
PROTOCOL = "blis-v1"


def reference(profile, *, competitive=False):
    if profile not in PROFILES:
        raise ValueError("Unknown workload")
    folder = BASELINES / "competitive" if competitive else BASELINES
    record = json.loads((folder / f"{profile}.json").read_text())
    validate(record["settings"])
    if competitive:
        rows = record["tested"]
        for row in rows:
            validate({key: value for key, value in row.items() if key != "good"})
        if (record["settings"] | {"good": record["good"]}) not in rows or record[
            "good"
        ] != max(row["good"] for row in rows):
            raise ValueError("Competitive baseline must be the best replay")
    requests = list(trace(profile))
    digest = hashlib.sha256(b"".join(map(encode, requests))).hexdigest()
    if (
        record["mode"] != "simulation"
        or record["profile"] != profile
        or record["trace_sha256"] != digest
        or (not competitive and record["settings"] != DEFAULTS)
        or record["simulator"] != PIN
        or record["offered"] != len(requests)
        or not 0 <= record["good"] <= len(requests)
        or record["scenario_sha256"] != hashlib.sha256(TEMPLATE.encode()).hexdigest()
    ):
        raise ValueError("Baseline and experiment do not match")
    return record


def description(profile, base):
    return (
        f"CPU simulation of one hour on BLIS, Llama 3.1 8B Instruct, vLLM, H100, TP1. {MIXES[profile]} "
        "Maximize the number of requests with first token within 1 second (5 for at least 8192 input tokens) "
        "and remaining tokens averaging at most 50 ms each. Timeouts and drops earn zero. "
        "The simulator assumes correct tokens. This measures simulated timing only. "
        f"Baseline {base['good']} of {base['offered']} with {json.dumps(base['settings'])}. "
        f"Submit one JSON object with all four keys, choosing one value per key from {json.dumps(OPTIONS)}. "
        "Do not submit scores or change the model, hardware, request stream or timing rules."
    )


async def main():
    parser = argparse.ArgumentParser(
        description="Simulate one full hour of traffic on the CPU. Results never count as hardware evidence."
    )
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument(
        "--settings",
        type=json.loads,
        default={},
        help="JSON overrides for the reference configuration",
    )
    parser.add_argument(
        "--competitive", action="store_true", help="Start from the tuned settings"
    )
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    if not isinstance(opt.settings, dict):
        parser.error("--settings expects a JSON object")
    config = (
        reference(opt.profile, competitive=opt.competitive)["settings"] | opt.settings
    )
    validate(config)
    result = await simulate(opt.profile, config)
    text = json.dumps(result, indent=2) + "\n"
    if opt.out:
        opt.out.parent.mkdir(parents=True, exist_ok=True)
        with opt.out.open("x") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
