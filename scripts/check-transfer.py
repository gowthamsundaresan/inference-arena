import argparse
import asyncio
import json

from inference_arena.simulation.blis import simulate, validate
from inference_arena.simulation.runner import reference
from inference_arena.workload import DEFAULT_SEED, PROFILES


async def pair(profile, base, candidate, seed):
    control = await simulate(profile, base, seed=seed)
    trial = await simulate(profile, candidate, seed=seed)
    if any(
        control[key] != trial[key]
        for key in ("trace_sha256", "scenario_sha256", "offered", "simulator")
    ):
        raise ValueError("Unpaired replay")
    return dict(
        seed=seed,
        baseline=control,
        candidate=trial,
        delta=trial["good"] - control["good"],
    )


async def main():
    parser = argparse.ArgumentParser(
        description="Replay a frozen candidate and its tuned baseline on new traffic seeds."
    )
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--settings", type=json.loads, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if (
        len(set(args.seeds)) != len(args.seeds)
        or DEFAULT_SEED in args.seeds
        or min(args.seeds) < 1
    ):
        parser.error("Provide distinct positive seeds excluding the tuning seed")
    base = reference(args.profile, competitive=True)["settings"]
    if not isinstance(args.settings, dict):
        parser.error("--settings expects a JSON object")
    candidate = base | args.settings
    validate(candidate)
    if base == candidate:
        parser.error("The candidate equals the tuned baseline")
    for seed in args.seeds:
        print(json.dumps(await pair(args.profile, base, candidate, seed)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
