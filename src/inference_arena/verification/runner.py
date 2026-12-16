import asyncio
import json
import os
import statistics
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

from ..frontier.gpu import reward
from . import ptx


def root():
    folder = os.environ.get("ARENA_KERNEL_ROOT")
    if not folder or not Path(folder).is_absolute():
        raise ValueError(
            "Set ARENA_KERNEL_ROOT to a private absolute directory for this run"
        )
    return Path(folder)


def artifact(identity):
    folder = root() / identity
    meta, _ = ptx.load(folder)
    if ptx.build_id(meta) != identity:
        raise ValueError("Build identity changed")
    return folder


def command(name):
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "-i",
        "--pull=never",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=1g,mode=1777",
        "-e",
        "HOME=/tmp",
        "--user=65534:65534",
        "--gpus=device=0",
        "--memory=16g",
        "--cpus=2",
        "--pids-limit=256",
        "--log-driver=none",
        "--entrypoint=python",
        "inference-arena-gpu:v2",
        "-I",
        "-m",
        "inference_arena.verification.worker",
    ]


async def evaluate(source):
    folder = root()
    name = "arena-" + uuid.uuid4().hex
    proc = await asyncio.create_subprocess_exec(
        *command(name),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        limit=4 * ptx.MAX_PTX,
    )
    try:
        async with asyncio.timeout(600):
            proc.stdin.write(source.encode())
            await proc.stdin.drain()
            proc.stdin.close()
            line = await proc.stdout.readline()
            if not line or await proc.wait():
                raise RuntimeError(
                    "CUDA worker failed. Check image, device and driver."
                )
            return record(folder, source, json.loads(line))
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
            cleanup = await asyncio.create_subprocess_exec(
                "docker",
                "rm",
                "-f",
                name,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await cleanup.wait()


def record(folder, source, result):
    if "error" in result:
        return dict(reward=0.0, error=result["error"][:1500])
    data = result["ptx"].encode()
    build = result["build"]
    digest = ptx.digest(data)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    identity = ptx.build_id(build)
    dest = folder / identity
    timings = result["timings"]
    score = dict(reward=0.0, build_id=identity, ptx_sha256=digest)
    if timings is not None:
        cases = timings["cases"]
        if len(cases) != 4:
            raise ValueError("Incomplete GPU run")
        for case in cases:
            baseline, trial = case["samples_ns"]
            if any(
                len(row) != 9 or any(type(n) is not int or n <= 0 for n in row)
                for row in (baseline, trial)
            ):
                raise ValueError("Invalid GPU timing samples")
            case["ratio"] = statistics.median(baseline) / statistics.median(trial)
        ratio = statistics.geometric_mean(c["ratio"] for c in cases)
        timings["speedup"] = ratio
        score.update(reward=reward(ratio, cases), speedup=ratio)
    else:
        score.update(error="Numerical agreement or input integrity failed")
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        ptx.save(path, source, data, build)
        if not dest.exists():
            path.rename(dest)
        else:
            previous, _ = ptx.load(dest)
            if previous != build:
                raise ValueError("Build identity changed")
    (dest / f"trial-{uuid.uuid4().hex}.json").write_text(
        json.dumps(dict(score=score, timings=timings, build=build)) + "\n"
    )
    return score
