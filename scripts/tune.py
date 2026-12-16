import argparse
import asyncio
import json
import shlex
from itertools import product
from pathlib import Path

from inference_arena.simulation.blis import DEFAULTS, simulate, validate
from inference_arena.simulation.runner import BASELINES, reference
from inference_arena.workload import PROFILES

FIELDS = tuple(DEFAULTS)
OUTPUT = BASELINES / "competitive"


SEEDS = {
    "burst": ((8192, 512, 0.9, True), 53296),
    "long-tail": ((9216, 256, 0.9, True), 21311),
    "cache-churn": ((8192, 512, 0.9, True), 6356),
    "long-decode": ((2048, 512, 0.95, True), 7046),
    "shift": ((8192, 512, 0.9, True), 14196),
}


async def tune(name, semaphore, reuse):
    base = reference(name)
    incumbent, score = SEEDS[name]
    trials = {incumbent: score}
    script = Path("tasks", name, "solution/solve.sh").read_text()
    oracle = json.loads(shlex.split(script.splitlines()[-1])[1])
    keys = [incumbent]
    if trials[incumbent] < base["offered"]:
        keys.extend(product((2048, 8192, 9216), (512, 256), (0.95, 0.9), (True,)))
    keys.append(tuple(oracle[k] for k in FIELDS))

    async def replay(key):
        settings = dict(zip(FIELDS, key, strict=True))
        validate(settings)
        batch, seq, gpu, cache = key
        path = Path("runs/comparison", f"{name}-{batch}-{seq}-{gpu}-{int(cache)}.json")
        if reuse and path.exists():
            row = json.loads(path.read_text())
        else:
            async with semaphore:
                row = await simulate(name, settings)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(row, indent=2) + "\n")
        for field in (
            "mode",
            "profile",
            "simulator",
            "trace_sha256",
            "scenario_sha256",
            "offered",
        ):
            if row[field] != base[field]:
                raise ValueError(f"Mismatched {field} in {path}")
        if (
            row["settings"] != settings
            or not 0 <= row["good"] <= row["offered"]
            or trials.setdefault(key, row["good"]) != row["good"]
            or settings == DEFAULTS
            and row["good"] != base["good"]
        ):
            raise ValueError(f"Inconsistent replay in {path}")
        return row

    rows = await asyncio.gather(*(replay(k) for k in dict.fromkeys(keys)))
    best = max(rows, key=lambda x: x["good"])
    if best["good"] < base["offered"]:
        rows.append(
            await replay(tuple(best["settings"][k] for k in FIELDS[:-1]) + (False,))
        )
        best = max(rows, key=lambda x: x["good"])
    if best["good"] < max(base["good"], *trials.values()):
        raise ValueError(f"Regression for {name}")
    best["tested"] = [
        dict(zip(FIELDS, key, strict=True)) | {"good": good}
        for key, good in trials.items()
    ]
    print(name, len(rows), "replays,", best["good"], "on time", flush=True)
    return best


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument(
        "--reuse",
        action="store_true",
        help="Reuse local replay files in runs/comparison",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    semaphore = asyncio.Semaphore(args.jobs)
    records = await asyncio.gather(
        *(tune(name, semaphore, args.reuse) for name in PROFILES)
    )
    OUTPUT.mkdir(exist_ok=True)
    for record in records:
        (OUTPUT / f"{record['profile']}.json").write_text(
            json.dumps(record, indent=2) + "\n"
        )


if __name__ == "__main__":
    asyncio.run(main())
