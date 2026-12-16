import hashlib
import heapq
import json
import os
from collections import OrderedDict
from functools import cache
from pathlib import Path
from urllib.request import urlopen

TITLE = "KV routing"
SUMMARY = "Route prompt processing across three workers, choosing local reuse, KV transfer or recomputation under changing link load."
FIELDS = {
    "rank": "queue local remote transfer link prefill decode pressure tokens worker",
    "retain": "tokens reused pressure queue",
}
GUIDE = """Minimize rank across all feasible worker and source pairs. queue is predicted worker wait, local is resident prefix tokens, remote is additional tokens copied from another cache (0 for local recomputation), transfer is copy time, link is shared link wait (0 when local), prefill is remaining compute time, decode estimates worker occupancy after prefill using a fixed 256-token forecast, pressure is resident fraction, tokens is input length, worker is 0..2. Times are ms. At prefill completion, retain > 0 admits the prompt into an LRU prefix cache. reused counts locally reused and copied tokens. First token must arrive within 175 ms plus 0.008 ms per input token. Score balances two Mooncake trace families. Arrivals are accelerated, with bandwidth changes mid-window. Transfer occupies a shared link, and can overlap worker wait."""
CONTROLS = {
    "least-queued": dict(rank="queue+100000*remote", retain="1"),
    "locality": dict(rank="queue+prefill+100000*remote", retain="1"),
    "network-aware": dict(rank="max(queue,link+transfer)+prefill", retain="1"),
    "load-aware": dict(rank="max(queue,link+transfer)+prefill+decode", retain="1"),
}
REVISION = "3cca71daccf2a7afb8fe3f0295358f70e3a69fdb"
DIGESTS = {
    "conversation": "b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df",
    "toolagent": "48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71",
}


def root():
    return Path(
        os.environ.get(
            "ARENA_INPUTS",
            Path(os.environ.get("SWARM_PROJECT_ROOT", ".")) / "runs" / "inputs",
        )
    )


def fetch():
    directory = root()
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in DIGESTS.items():
        path = directory / f"{name}.jsonl"
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://raw.githubusercontent.com/kvcache-ai/Mooncake/{REVISION}/FAST25-release/traces/{name}_trace.jsonl"
        with urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Trace digest mismatch for {name}")
        path.write_bytes(data)


@cache
def load(name):
    data = (root() / f"{name}.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGESTS[name]:
        raise ValueError("Invalid Mooncake trace")
    return [json.loads(line) for line in data.splitlines()]


def prefix(cache, blocks):
    for i, block in enumerate(blocks):
        if block not in cache:
            return i * 512
    return len(blocks) * 512


def admit(cache, blocks, capacity):
    for key in reversed(blocks[:capacity]):
        cache[key] = None
        cache.move_to_end(key)
    while len(cache) > capacity:
        cache.popitem(last=False)


def window(policy, seed):
    family = seed % 2
    source = load(tuple(DIGESTS)[family])
    start = (len(source) // 2 if seed >= 1000 else 0) + ((seed % 1000) // 2) * 733
    workers = [0.0] * 3
    estimated = [0.0] * 3
    caches = [OrderedDict() for _ in workers]
    capacity = (256, 768, 1536)[(seed // 2) % 3]
    pending = []
    link = 0
    results = []
    speed = (0.22, 0.38, 0.15)[(seed // 2) % 3]
    for i, r in enumerate(source[start : start + 420]):
        at = (r["timestamp"] - source[start]["timestamp"]) * speed
        while pending and pending[0][0] <= at:
            _, _, worker, blocks = heapq.heappop(pending)
            admit(caches[worker], blocks, capacity)
        tokens = r["input_length"]
        blocks = r["hash_ids"][: tokens // 512]
        hits = [prefix(c, blocks) for c in caches]
        bandwidth = 55 if 125 <= i < 280 else 310
        choices = []
        for w, local in enumerate(hits):
            queue = max(0, estimated[w] - at)
            for hit in sorted({local, max(hits)}):
                remote = hit - local
                transfer = 1.5 + remote / bandwidth if remote else 0
                delay = max(0, link - at) if remote else 0
                prefill = 3 + (tokens - hit) * (0.008 + 0.001 * w)
                info = dict(
                    queue=queue,
                    local=local,
                    remote=remote,
                    transfer=transfer,
                    link=delay,
                    prefill=prefill,
                    decode=0.16 * 256 * (1.12 - 0.1 * w),
                    pressure=len(caches[w]) / capacity,
                    tokens=tokens,
                    worker=w,
                )
                choices.append((policy["rank"](info), info))
        _, choice = min(choices, key=lambda option: option[0])
        w = choice["worker"]
        if choice["remote"]:
            link = at + choice["link"] + choice["transfer"]
        estimated[w] = (
            at
            + max(choice["queue"], choice["link"] + choice["transfer"])
            + choice["prefill"]
            + choice["decode"]
        )
        latency = (
            max(workers[w] - at, choice["link"] + choice["transfer"])
            + choice["prefill"]
        )
        workers[w] = at + latency + 0.16 * r["output_length"] * (1.12 - 0.1 * w)
        keep = policy["retain"](dict(choice, reused=choice["local"] + choice["remote"]))
        if keep > 0:
            heapq.heappush(pending, (at + latency, i, w, blocks))
        results.append((family, latency <= 175 + 0.008 * tokens))
    return results


def replay(policy, seeds):
    for seed in seeds:
        yield window(policy, seed)
