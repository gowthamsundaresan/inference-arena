import argparse
import json
import os
import stat
from pathlib import Path

from ..frontier.engine import CPU, GPU, baseline, improves, score


def unique_object(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Repeated key")
    return values


def read_artifact(path, limit):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file")
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Oversized submission")
    return data.decode("utf8")


def verify(name, artifacts, output):
    if name in GPU:
        from ..frontier.gpu import benchmark, require_devices

        require_devices(name)
    try:
        if name == "paged-attention":
            candidate = read_artifact(artifacts / "attention.cu", 65536)
        else:
            candidate = json.loads(
                read_artifact(artifacts / "candidate.json", 8192),
                object_pairs_hook=unique_object,
            )
    except (ValueError, OSError, RecursionError):
        return 0.0
    if name in GPU:
        try:
            return benchmark(name, candidate, output)
        except ValueError:
            return 0.0
    _, base = baseline(name)
    try:
        trial = score(name, candidate)
    except (ValueError, RecursionError):
        return 0.0
    (output / "replay.json").write_text(
        json.dumps(dict(baseline=base, candidate=trial), indent=2) + "\n"
    )
    return trial["balanced_ppm"] / 1_000_000 if improves(trial, base) else 0.0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=[*CPU, *GPU])
    args = parser.parse_args()
    output = Path("/logs/verifier")
    output.mkdir(parents=True, exist_ok=True)
    reward = verify(args.task, Path("/logs/artifacts"), output)
    (output / "reward.txt").write_text(f"{reward}\n")
