"""Generate trusted token references and replay fixed arrivals against vLLM."""

import argparse
import asyncio
import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from random import Random

import aiohttp

from inference_arena.workload import (
    DEFAULT_SEED,
    PROFILES,
    encode,
    integer,
    score,
    trace,
)

PROTOCOL = "greedy-token-ids-v1"
TIMEOUT_SECONDS = 150


def digest(value):
    canonical = json.dumps(
        value, separators=(",", ":"), sort_keys=True, allow_nan=False
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tokens(seed, length):
    rng = Random(seed)
    return [rng.randrange(256, 16000) for _ in range(length)]


@lru_cache(maxsize=4)
def shared(prefix, length):
    return tokens(f"{PROTOCOL}/{prefix}", length)


def prompt(r):
    return shared(r.prefix_id, r.prefix_tokens) + tokens(
        r.content_seed, r.input_tokens - r.prefix_tokens
    )


class Rejected(Exception):
    pass


class InvalidStream(Exception):
    pass


async def completion(client, url, model, request):
    ids = prompt(request)
    payload = {
        "model": model,
        "prompt": ids,
        "max_tokens": request.output_tokens,
        "temperature": 0,
        "seed": 0,
        "stream": True,
        "ignore_eos": True,
        "add_special_tokens": False,
        "return_token_ids": True,
    }
    clock = asyncio.get_running_loop().time
    output = []
    first = last = None
    finished = False
    checked_input = False
    async with client.post(url, json=payload, allow_redirects=False) as response:
        if response.status in (429, 503):
            raise Rejected
        if response.status != 200:
            raise InvalidStream(f"HTTP {response.status}")
        async for line in response.content:
            received = clock()
            line = line.strip()
            if not line or line.startswith(b":"):
                continue
            if not line.startswith(b"data:"):
                raise InvalidStream("Expected an SSE data line")
            data = line[5:].strip()
            if data == b"[DONE]":
                if (
                    not finished
                    or len(output) != request.output_tokens
                    or not checked_input
                ):
                    raise InvalidStream("Incomplete token stream")
                return first, last, digest(output)
            chunk = json.loads(data)
            if not isinstance(chunk, dict) or "error" in chunk:
                raise InvalidStream("Server reported an error")
            choices = chunk.get("choices")
            if choices == [] and chunk.get("usage"):
                continue
            if finished or not isinstance(choices, list) or len(choices) != 1:
                raise InvalidStream("Expected exactly one completion")
            choice = choices[0]
            if not isinstance(choice, dict) or choice.get("index") != 0:
                raise InvalidStream("Unexpected completion index")
            if choice.get("prompt_token_ids") is not None:
                if choice["prompt_token_ids"] != ids:
                    raise InvalidStream("Server changed the prompt")
                checked_input = True
            delta = choice.get("token_ids")
            if not isinstance(delta, list) or any(
                type(i) is not int or i < 0 for i in delta
            ):
                raise InvalidStream("Missing or invalid generated token IDs")
            if delta:
                if first is None:
                    first = received
                last = received
                output.extend(delta)
            if len(output) > request.output_tokens:
                raise InvalidStream("Excess output")
            reason = choice.get("finish_reason")
            if reason is not None:
                if reason != "length":
                    raise InvalidStream("Unexpected stop reason")
                finished = True
    raise InvalidStream("No end marker")


def identity(requests, profile, seed, model, revision):
    h = hashlib.sha256()
    for r in requests:
        h.update(encode(r))
    return {
        "protocol": PROTOCOL,
        "profile": profile,
        "seed": seed,
        "model": model,
        "revision": revision,
        "trace_sha256": h.hexdigest(),
    }


def load_reference(path, spec, requests):
    doc = json.loads(path.read_text())
    if doc["identity"] != spec:
        raise ValueError("Reference model, revision, protocol or trace differs")
    values = doc["hashes"]
    if (
        not isinstance(values, list)
        or len(values) != len(requests)
        or any(
            not isinstance(x, str)
            or len(x) != 64
            or any(c not in "0123456789abcdef" for c in x)
            for x in values
        )
    ):
        raise ValueError("Invalid reference hashes")
    return values


async def reference(client, url, spec, requests, path, workers):
    # A checkpoint only contains fully validated completions. Never overwrite a reference.
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = path.with_suffix(path.suffix + ".partial")
    hashes = [None] * len(requests)
    if checkpoint.exists():
        with checkpoint.open() as stream:
            if json.loads(next(stream)) != spec:
                raise ValueError(
                    "Reference checkpoint belongs to a different experiment"
                )
            for line in stream:
                rid, value = json.loads(line)
                if (
                    integer(rid) >= len(hashes)
                    or hashes[rid] is not None
                    or not isinstance(value, str)
                    or not re.fullmatch("[a-f0-9]{64}", value)
                ):
                    raise ValueError("Invalid reference checkpoint entry")
                hashes[rid] = value
    else:
        with checkpoint.open("x") as stream:
            print(json.dumps(spec), file=stream)
    remaining = (r for r in requests if hashes[r.id] is None)
    with checkpoint.open("a") as stream:

        async def worker():
            for r in remaining:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    _, _, result = await completion(client, url, spec["model"], r)
                hashes[r.id] = result
                print(json.dumps([r.id, result]), file=stream, flush=True)

        async with asyncio.TaskGroup() as group:
            for _ in range(workers):
                group.create_task(worker())
    with path.open("x") as stream:
        json.dump({"identity": spec, "hashes": hashes}, stream)
    load_reference(path, spec, requests)
    checkpoint.unlink()


async def measure(
    client, url, spec, requests, expected, dest, capacity, timeout=TIMEOUT_SECONDS
):
    """No client-side waiting queue. A missed dispatch invalidates the run."""
    loop = asyncio.get_running_loop()
    outstanding = set()
    rows = []
    path = dest / "observations.jsonl"
    with path.open("x") as log:
        epoch = loop.time()

        def us(t):
            return round((t - epoch) * 1_000_000)

        async def dispatch(r):
            sent = loop.time()
            row = {"id": r.id, "sent_us": us(sent)}
            try:
                async with asyncio.timeout_at(epoch + r.arrival_us / 1e6 + timeout):
                    first, last, output_hash = await completion(
                        client, url, spec["model"], r
                    )
                if us(last) <= us(first):
                    raise InvalidStream("Tokens arrived in one indistinguishable batch")
                row.update(
                    status="ok",
                    first_us=us(first),
                    last_us=us(last),
                    output_tokens=r.output_tokens,
                    output_sha256=output_hash,
                    quality_ok=output_hash == expected[r.id],
                )
            except TimeoutError:
                row.update(status="timeout")
            except Rejected:
                row.update(status="rejected")
            except (InvalidStream, aiohttp.ClientError, ValueError, OSError) as exc:
                row.update(
                    status="error",
                    reason=str(exc)
                    if isinstance(exc, InvalidStream)
                    else type(exc).__name__,
                )
            print(json.dumps(row), file=log, flush=True)
            rows.append(row)

        async with asyncio.TaskGroup() as group:
            for r in requests:
                due = epoch + r.arrival_us / 1e6
                while (delay := due - loop.time()) > 0:
                    await asyncio.sleep(delay)
                if len(outstanding) >= capacity:
                    raise RuntimeError(
                        "Client capacity exhausted. Discard this run and raise --capacity."
                    )
                task = group.create_task(dispatch(r))
                outstanding.add(task)
                task.add_done_callback(outstanding.discard)
    if len(rows) != len(requests):
        raise RuntimeError("Incomplete run")
    return rows


def summary(requests, rows):
    counts = Counter(row["status"] for row in rows)
    by_id = {r.id: r for r in requests}
    delays = sorted(row["sent_us"] - by_id[row["id"]].arrival_us for row in rows)
    valid = [row for row in rows if row["status"] == "ok"]
    first = sorted(row["first_us"] - by_id[row["id"]].arrival_us for row in valid)

    def pct(series, p):
        return series[math.ceil(p * len(series)) - 1] / 1000 if series else None

    return {
        **score(requests, rows),
        "statuses": dict(counts),
        "mismatches": sum(not r["quality_ok"] for r in valid),
        "dispatch_p99_ms": pct(delays, 0.99),
        "dispatch_max_ms": pct(delays, 1),
        "first_token_p50_ms": pct(first, 0.50),
        "first_token_p99_ms": pct(first, 0.99),
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("probe", "reference", "measure"))
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--reference", type=Path)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel requests during reference generation",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=2048,
        help="Abort a timed run if this many requests are in flight",
    )
    parser.add_argument("--hardware")
    parser.add_argument("--engine")
    parser.add_argument("--settings", type=json.loads, default={})
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    if (
        min(opt.capacity, opt.workers) < 1
        or opt.seed < 0
        or not isinstance(opt.settings, dict)
    ):
        parser.error(
            "Use positive limits, a nonnegative seed and a JSON object for settings"
        )
    if not opt.model.strip() or not opt.revision.strip():
        parser.error("Provide a model ID and checkpoint revision")
    if opt.mode != "probe" and opt.reference is None:
        parser.error("A reference file is required")
    requests = list(trace(opt.profile, opt.seed))
    spec = identity(requests, opt.profile, opt.seed, opt.model, opt.revision)
    # Disable the library's connection queue and enforce absolute deadlines ourselves.
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(limit=0),
        timeout=aiohttp.ClientTimeout(total=None),
        read_bufsize=512 * 1024,
        cookie_jar=aiohttp.DummyCookieJar(),
        trust_env=False,
    ) as client:
        if opt.mode == "probe":
            # Use two prompts from the trace without producing admissible measurements.
            for request in (
                requests[0],
                max(requests, key=lambda r: r.input_tokens + r.output_tokens),
            ):
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    first, last, _ = await completion(
                        client, opt.url, opt.model, request
                    )
                if round((last - first) * 1e6) < 1:
                    raise InvalidStream(
                        "Check whether the proxy buffers streaming responses"
                    )
                print(
                    f"Stream verified for {request.input_tokens} input and {request.output_tokens} output tokens"
                )
            return
        if opt.mode == "reference":
            await reference(client, opt.url, spec, requests, opt.reference, opt.workers)
            print("Reference complete", file_digest(opt.reference))
            return
        if not (opt.hardware and opt.engine and opt.out):
            parser.error("measure requires --hardware, --engine and --out")
        expected = load_reference(opt.reference, spec, requests)
        opt.out.mkdir(parents=True, exist_ok=False)
        rows = await measure(
            client, opt.url, spec, requests, expected, opt.out, opt.capacity
        )
        result = summary(requests, rows)
        record = {
            "identity": spec,
            "hardware": opt.hardware,
            "engine": opt.engine,
            "settings": opt.settings,
            "reference_sha256": digest(expected),
            "observations_sha256": file_digest(opt.out / "observations.jsonl"),
            "result": result,
        }
        (opt.out / "run.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
