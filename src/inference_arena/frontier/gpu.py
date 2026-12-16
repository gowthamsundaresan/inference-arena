import json
import math
import random
import statistics
import time

from .policy import compile_policy

DEVICES = {"paged-attention": 1, "moe-dispatch": 2}
DISPATCH = {
    "priority": "expert tokens batch",
    "rank": "expert tokens batch gpu load jobs home",
}
PLACEMENTS = {
    "static": dict(priority="expert", rank="1-home"),
    "balanced": dict(priority="-tokens", rank="load"),
    "local": dict(priority="-tokens", rank="gpu"),
}


def require_devices(name):
    import torch

    if torch.cuda.device_count() < DEVICES[name]:
        raise RuntimeError(
            f"{name} requires {DEVICES[name]} CUDA device(s). No CPU score is available."
        )
    if name == "moe-dispatch" and not all(
        torch.cuda.can_device_access_peer(i, 1 - i) for i in range(2)
    ):
        raise RuntimeError("Two peer-accessible GPUs are required")


def plan(policy, counts):
    batch = sum(counts) // 2
    work = [dict(expert=e, tokens=n, batch=batch) for e, n in enumerate(counts) if n]
    loads = [0, 0]
    jobs = [0, 0]
    result = []
    for row in sorted(work, key=policy["priority"]):
        e = row["expert"]
        ranks = [
            policy["rank"](
                dict(row, gpu=i, load=loads[i], jobs=jobs[i], home=int(e % 2 == i))
            )
            for i in range(2)
        ]
        gpu = int(ranks[1] < ranks[0])
        loads[gpu] += row["tokens"]
        jobs[gpu] += 1
        result.append((e, gpu))
    return result


def attention_cases(torch, source, output):
    import cupy as cp

    from ..verification.ptx import ENTRY, compile_ptx, save

    target = "".join(map(str, torch.cuda.get_device_capability(0)))
    data, meta = compile_ptx(source, target)
    save(output, source, data, meta)
    module = cp.RawModule(path=str(output / "attention.ptx"))
    kernel = module.get_function(ENTRY)
    for seed, lengths, shared in [
        (9, [17, 257, 1000, 4097], 0),
        (11, [2048, 3072, 4095, 8192] * 3, 64),
        (17, [127, 16384, 1025, 501] * 2, 0),
        (21, [31, 32, 33, 65, 66], 1),
    ]:
        yield attention_case(torch, cp, kernel, seed, lengths, shared)


def attention_case(torch, cp, kernel, seed, lengths, shared):
    batch = len(lengths)
    pages = (max(lengths) + 15) // 16
    gen = torch.Generator(device="cuda:0").manual_seed(seed)

    def tensor(*shape):
        return torch.randn(shape, generator=gen, device="cuda:0", dtype=torch.float16)

    q = tensor(batch, 8, 64)
    k = tensor(batch * pages, 16, 2, 64)
    v = tensor(batch * pages, 16, 2, 64)
    table = torch.randperm(
        batch * pages, generator=gen, device="cuda:0", dtype=torch.int32
    ).reshape(batch, pages)
    if shared:
        table[1:, :shared] = table[0, :shared].clone()
    lens = torch.tensor(lengths, device="cuda:0", dtype=torch.int32)
    mask = torch.arange(pages * 16, device="cuda:0")[None, :] < lens[:, None]

    def reference():
        def gather(x):
            return x[table].reshape(batch, pages * 16, 2, 64).transpose(1, 2)

        return torch.nn.functional.scaled_dot_product_attention(
            q[:, :, None, :],
            gather(k),
            gather(v),
            attn_mask=mask[:, None, None, :],
            enable_gqa=True,
        ).squeeze(2)

    out = torch.empty_like(q)
    args = tuple(cp.from_dlpack(x) for x in (q, k, v, table, lens, out)) + (
        cp.int32(pages),
    )
    stream = cp.cuda.ExternalStream(torch.cuda.current_stream(0).cuda_stream)

    def trial():
        out.fill_(float("nan"))
        kernel((batch, 8), (128,), args, stream=stream)
        return out

    return reference, trial, (q, k, v, table, lens)


def moe_cases(torch, candidate):
    policy = compile_policy(DISPATCH, candidate)
    gen = torch.Generator(device="cuda:0").manual_seed(806)

    def rand(*shape):
        return torch.randn(shape, generator=gen, device="cuda:0", dtype=torch.float16)

    weights = []
    for _ in range(8):
        up, down = rand(1024, 2048) / 32, rand(2048, 1024) / 45
        weights.append(((up, down), (up.to("cuda:1"), down.to("cuda:1"))))
    for batch, hot in [(32, 0), (256, 3), (1024, 6), (512, 2)]:
        yield moe_case(torch, policy, weights, rand(batch, 1024), batch, hot)


def moe_case(torch, policy, weights, x, batch, hot):
    rng = random.Random(310 + batch)
    groups = [[] for _ in weights]
    for i in range(batch):
        a = hot if rng.random() < 0.72 else rng.randrange(8)
        b = (a + 1 + rng.randrange(7)) % 8
        groups[a].append(i)
        groups[b].append(i)
    counts = list(map(len, groups))
    indices = [
        torch.tensor(group, dtype=torch.long, device="cuda:0") for group in groups
    ]

    def run(rules):
        decisions = plan(rules, counts)
        outputs = []
        for e, device in decisions:
            up, down = weights[e][device]
            rows = x.index_select(0, indices[e]).to(f"cuda:{device}", non_blocking=True)
            values = torch.nn.functional.silu(rows @ up) @ down
            outputs.append((e, values))
        out = torch.zeros_like(x)
        for e, values in outputs:
            out.index_add_(
                0, indices[e], values.to("cuda:0", non_blocking=True), alpha=0.5
            )
        return out

    controls = [compile_policy(DISPATCH, v) for v in PLACEMENTS.values()]
    return [lambda p=p: run(p) for p in controls], lambda: run(policy), (x,)


def measure(torch, fn, devices):
    def sync():
        for i in range(devices):
            torch.cuda.synchronize(i)

    sync()
    start = time.perf_counter_ns()
    result = fn()
    sync()
    return time.perf_counter_ns() - start, result


def benchmark(name, candidate, output):
    import torch

    if name == "moe-dispatch":
        try:
            compile_policy(DISPATCH, candidate)
        except ValueError:
            return 0.0
    cases = (
        attention_cases(torch, candidate, output)
        if name == "paged-attention"
        else moe_cases(torch, candidate)
    )
    metrics = []
    with torch.inference_mode():
        for references, trial, inputs in cases:
            refs = references if isinstance(references, list) else [references]
            expected = refs[0]().clone()
            original = [x.clone() for x in inputs]
            runners = [*refs, trial]
            durations = [[] for _ in runners]
            for i in range(13):
                order = list(range(len(runners)))
                random.Random(i).shuffle(order)
                for j in order:
                    elapsed, actual = measure(torch, runners[j], DEVICES[name])
                    if not torch.allclose(actual, expected, rtol=0.005, atol=0.002):
                        return 0.0
                    if i >= 4:
                        durations[j].append(elapsed)
            if any(
                not torch.equal(x, y) for x, y in zip(original, inputs, strict=True)
            ):
                return 0.0
            medians = [statistics.median(samples) for samples in durations]
            metrics.append(
                dict(samples_ns=durations, ratio=min(medians[:-1]) / medians[-1])
            )
    ratio = statistics.geometric_mean(m["ratio"] for m in metrics)
    (output / "timings.json").write_text(
        json.dumps(dict(cases=metrics, speedup=ratio), indent=2) + "\n"
    )
    return reward(ratio, metrics)


def reward(ratio, metrics):
    return (
        1 - 1 / ratio
        if math.isfinite(ratio)
        and ratio > 1.02
        and min(m["ratio"] for m in metrics) >= 0.95
        else 0.0
    )
