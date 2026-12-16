import argparse
import asyncio
import json
import os
import stat
from pathlib import Path

from ..simulation.blis import simulate, validate
from ..simulation.runner import reference


def unique_object(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Repeated key")
    return values


def read_candidate(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file")
        data = stream.read(4097)
    if len(data) > 4096:
        raise ValueError("Oversized submission")
    config = json.loads(data.decode("utf8"), object_pairs_hook=unique_object)
    validate(config)
    return config


async def verify(profile, artifact, output, *, competitive=False):
    base = reference(profile, competitive=competitive)
    try:
        candidate = read_candidate(artifact)
    except (ValueError, OSError, RecursionError):
        return 0.0
    result = await simulate(profile, candidate)
    if (
        result["trace_sha256"] != base["trace_sha256"]
        or result["offered"] != base["offered"]
    ):
        raise ValueError("Mismatched replay")
    (output / "simulation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result["good"] / result["offered"] if result["good"] > base["good"] else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("profile")
    parser.add_argument("--competitive", action="store_true")
    args = parser.parse_args()
    output = Path("/logs/verifier")
    reward = asyncio.run(
        verify(
            args.profile,
            Path("/logs/artifacts/candidate.json"),
            output,
            competitive=args.competitive,
        )
    )
    (output / "reward.txt").write_text(f"{reward}\n")
