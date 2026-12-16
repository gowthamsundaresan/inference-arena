"""Build a Harbor configuration selection task from operator-owned replay logs."""

import hashlib
import json
import shutil
import sys
from pathlib import Path

from arena import encode, integer, score, trace

TASK = """schema_version = "1.4"

[verifier]
environment_mode = "separate"
timeout_sec = 60.0

[agent]
timeout_sec = 600.0

[environment]
cpus = 1
memory_mb = 1024
"""
MIXES = {
    "burst": "Short prompts. Two five-minute bursts at 40 requests/s with quiet recovery intervals.",
    "long-tail": "6 requests/s. About 10% of inputs are 8192 to 24576 tokens, the rest 128 to 512.",
    "cache-churn": "Four hot 8192-token prefixes, then unique prefixes, five idle minutes, churn, then reuse.",
    "long-decode": "2 requests/s. Short inputs and 1024 or 2048 output tokens.",
    "shift": "Three 20-minute phases. Short prompts at 10/s, long inputs at 3/s, long outputs at 2/s.",
}


def build(manifest, dest):
    meta = json.loads(manifest.read_text())
    profile = meta["profile"]
    requests = list(trace(profile, integer(meta["seed"])))
    digest = hashlib.sha256()
    for request in requests:
        digest.update(encode(request))
    fingerprint = digest.hexdigest()
    hardware = meta["hardware"]
    model = meta["model"]
    engine = meta["engine"]
    if not all(isinstance(s, str) and s.strip() for s in (hardware, model, engine)):
        raise ValueError("Record the hardware, model revision and engine version")
    configs, scores = [], []
    for run in meta["runs"]:
        if run["trace_sha256"] != fingerprint:
            raise ValueError("Mismatched trace")
        config = run["settings"]
        if not isinstance(config, dict) or config in configs:
            raise ValueError("Expected distinct settings")
        if not configs and config != {}:
            raise ValueError("Choice 0 must use engine defaults")
        observations = manifest.parent / run["observations"]
        if "observations_sha256" in run:
            with observations.open("rb") as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != run["observations_sha256"]
                ):
                    raise ValueError("Observations changed after comparison")
        with observations.open() as stream:
            result = score(requests, map(json.loads, stream))
        configs.append(config)
        scores.append(result["good"])
    if len(scores) < 2:
        raise ValueError("Measure the baseline and at least one alternative")
    if not any(s > scores[0] for s in scores):
        raise ValueError("No measured improvement. Keep collecting trials.")
    dest.mkdir(parents=True, exist_ok=False)
    env = dest / "environment"
    env.mkdir()
    tests = dest / "tests"
    tests.mkdir()
    (dest / "task.toml").write_text(TASK)
    (env / "Dockerfile").write_text("FROM python:3.13-slim\nWORKDIR /app\n")
    menu = "\n".join(
        f"{i}. {json.dumps(c, sort_keys=True)}" for i, c in enumerate(configs)
    )
    (dest / "instruction.md").write_text(f"""# Choose a serving configuration

{hardware} · {engine} · {model}

{MIXES[profile]}

Maximize the fraction of all requests completed correctly within the latency limits.
The first token must arrive within 1 second of scheduled arrival, or 5 seconds for
inputs of at least 8192 tokens. The remaining tokens must average at most 50 ms each.
Choice 0 uses engine defaults and scored {scores[0]} of {len(requests)}.
You must strictly beat it to earn a reward.

{menu}

Write just the integer choice ID to /logs/artifacts/choice.json. Your choice is
scored against measurements already recorded for this exact hour.
""")
    (tests / "choices.json").write_text(
        json.dumps(
            {
                "hardware": hardware,
                "engine": engine,
                "model": model,
                "mix": MIXES[profile],
                "settings": configs,
            },
            sort_keys=True,
        )
    )
    (tests / "scores.json").write_text(
        json.dumps(
            {
                "scores": scores,
                "offered": len(requests),
                "trace_sha256": fingerprint,
                "seed": meta["seed"],
                "profile": profile,
            }
        )
    )
    shutil.copyfile(Path(__file__).with_name("verify.py"), tests / "verify.py")
    script = tests / "test.sh"
    script.write_text("#!/bin/sh\nset -eu\nexec python -I /tests/verify.py\n")
    script.chmod(0o755)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python bundle.py MANIFEST.json TASK_DIRECTORY")
    build(Path(sys.argv[1]), Path(sys.argv[2]))
