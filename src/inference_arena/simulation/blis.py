"""Translate fixed Arena workloads to BLIS v4 traces and check every simulated outcome."""

import asyncio
import csv
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from ..workload import DEFAULT_SEED, encode, integer, on_time, trace

PIN = "v0.26.0+93da4b49d15c542ff60cadecf950b0f4f56d1aa2"
TEMPLATE = Path(__file__).with_name("scenario.yaml").read_text()
FIELDS = "request_id,client_id,tenant_id,slo_class,session_id,round_index,prefix_group,prefix_length,streaming,input_tokens,output_tokens,text_tokens,image_tokens,audio_tokens,video_tokens,reason_ratio,model,deadline_us,arrival_time_us,first_chunk_time_us,last_chunk_time_us,status".split(
    ","
)
OPTIONS = {
    "max_num_batched_tokens": [8192, 512, 1024, 2048, 4096, 7168, 9216, 16384],
    "max_num_seqs": [256, 8, 16, 32, 64, 128, 512],
    "gpu_memory_utilization": [0.9, 0.7, 0.8, 0.95],
    "enable_prefix_caching": [True, False],
}
DEFAULTS = {k: v[0] for k, v in OPTIONS.items()}


def validate(config):
    if not isinstance(config, dict) or config.keys() != OPTIONS.keys():
        raise ValueError(f"Supply exactly {list(OPTIONS)}")
    for key, allowed in OPTIONS.items():
        if type(config[key]) is not type(allowed[0]) or config[key] not in allowed:
            raise ValueError(f"Invalid {key}. Choose from {allowed}")


def scenario(config):
    validate(config)
    result = TEMPLATE
    for key, value in config.items():
        entry = f"      {key}: {json.dumps(DEFAULTS[key])}\n"
        if result.count(entry) != 1:
            raise ValueError(f"Missing or ambiguous scenario setting {key}")
        result = result.replace(entry, f"      {key}: {json.dumps(value)}\n")
    return result


def write_inputs(folder, requests, config):
    (folder / "arena.yaml").write_text(scenario(config))
    (folder / "trace.yaml").write_text(
        f"trace_version: 4\ntime_unit: microseconds\nmode: converted\nworkload_seed: {DEFAULT_SEED}\n"
    )
    with (folder / "trace.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for r in requests:
            # BLIS adds prefix_length to input_tokens. Arena counts the prefix inside the input.
            writer.writerow(
                [
                    r.id,
                    "arena",
                    "",
                    "",
                    "",
                    0,
                    r.prefix_id or "",
                    r.prefix_tokens,
                    "true",
                    r.input_tokens - r.prefix_tokens,
                    r.output_tokens,
                    0,
                    0,
                    0,
                    0,
                    0,
                    "",
                    r.arrival_us + 150_000_000,
                    r.arrival_us,
                    0,
                    0,
                    "ok",
                ]
            )


def binary():
    path = Path(os.environ.get("ARENA_BLIS", "runs/blis")).resolve(strict=True)
    env = {"GOMAXPROCS": "2", "PATH": os.defpath}
    doc = json.loads(
        subprocess.check_output([path, "version", "--json"], env=env, timeout=15)
    )
    if doc["inference_sim"] != PIN or doc["substrate"] != PIN:
        raise ValueError("Unexpected BLIS build. Use scripts/build-blis.sh")
    return path, env


def command(path, folder):
    return [
        path,
        "replay",
        "--scenarios",
        folder,
        "--scenario",
        "arena.yaml",
        "--trace-header",
        folder / "trace.yaml",
        "--trace-data",
        folder / "trace.csv",
        "--seed",
        str(DEFAULT_SEED),
    ]


async def simulate(profile, config):
    validate(config)
    path, env = await asyncio.to_thread(binary)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)

        def prepare():
            requests = list(trace(profile))
            write_inputs(folder, requests, config)
            return requests

        requests = await asyncio.to_thread(prepare)
        with (folder / "output.json").open("wb") as stream:
            proc = await asyncio.create_subprocess_exec(
                *command(path, folder),
                stdout=stream,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            try:
                async with asyncio.timeout(900):
                    _, err = await proc.communicate()
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        if proc.returncode:
            raise RuntimeError(err.decode(errors="replace")[-800:])

        def read():
            doc = json.loads((folder / "output.json").read_bytes())
            return summarize(profile, config, requests, doc)

        return await asyncio.to_thread(read)


def summarize(profile, config, requests, doc):
    if (
        doc["kind"] != "Result"
        or doc["schema_version"] != 4
        or doc["engine"]["kind"] != "vllm"
    ):
        raise ValueError("Wrong result format")
    offered = {f"request_{r.id}": r for r in requests}
    fates = Counter()
    first = []
    good = cached = preemptions = 0
    for row in doc["request_rows"]:
        r = offered.pop(row["id"], None)
        if (
            r is None
            or r.arrival_us != row["arrival_us"]
            or r.input_tokens != row["prompt_tokens"]
        ):
            raise ValueError("Mismatched or duplicate request")
        fate = row["fate"]
        fates[fate] += 1
        if fate in ("dropped", "timed_out"):
            continue
        if fate != "completed":
            raise ValueError(f"Unfinished replay: {fate}")
        ttft = integer(row["ttft_us"])
        last = integer(row["e2e_us"])
        if last <= ttft or integer(row["output_tokens"]) != r.output_tokens:
            raise ValueError("Invalid completion")
        first.append(ttft)
        cached += integer(row.get("cached_local_tokens", 0))
        preemptions += integer(row.get("preemptions", 0))
        good += int(on_time(r, ttft, last))
    if offered or not requests:
        raise ValueError("Missing request rows")
    first.sort()
    return {
        "mode": "simulation",
        "profile": profile,
        "settings": config,
        "simulator": PIN,
        "scenario_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest(),
        "trace_sha256": hashlib.sha256(b"".join(map(encode, requests))).hexdigest(),
        "good": good,
        "offered": len(requests),
        "fates": dict(fates),
        "cached_tokens": cached,
        "preemptions": preemptions,
        "p99_first_ms": first[(99 * len(first) - 1) // 100] / 1000 if first else None,
    }
