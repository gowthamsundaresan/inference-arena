import random
from dataclasses import dataclass

TITLE = "Adaptive scheduling"
SUMMARY = "Schedule mixed prompt lengths while protecting time to first token and the longest gap in every output stream."
FIELDS = {
    "priority": "wait prompt remaining slack active queued",
    "chunk": "active queued context pressure gap cost last wait remaining",
}
GUIDE = """At each iteration the lowest priority gets the next prefill chunk. wait is age in ms, prompt and remaining are input tokens, slack is first-token time left in ms, active counts decoding streams and queued counts unfinished prompts. chunk is the token budget (64 to 8192 in steps of 64). context is the total active context in tokens, pressure is context / 131072, gap is the stream limit in ms, cost is predicted decode-only ms, last is previous iteration ms. All active streams advance every iteration. First token deadlines are 240 ms for short and 1200 ms for long prompts. The per-window streaming gap cap is 24 or 32 ms. Every request counts. The score balances short and long requests."""
CONTROLS = {
    **{
        f"fcfs-{size}": dict(priority="-wait", chunk=str(size))
        for size in (256, 512, 1024, 2048, 4096)
    },
    "deadline": dict(priority="slack", chunk="(gap-cost)/0.008"),
    "reserve": dict(priority="slack-remaining*0.008", chunk="(gap-cost-3)/0.008"),
    **{
        f"shortest-{size}": dict(priority="remaining", chunk=str(size))
        for size in (512, 1024, 1536, 2048)
    },
    "shortest-reserve": dict(priority="remaining", chunk="(gap-cost-5)/0.008"),
}


@dataclass
class Request:
    at: float
    prompt: int
    output: int
    remaining: int
    first: float = 0
    worst: float = 0
    generated: int = 0

    @property
    def deadline(self):
        return 1200 if self.prompt >= 8192 else 240


def arrivals(seed):
    rng = random.Random(seed)
    t = 0
    for i in range(140):
        phase = i // 35
        rate = (18, 55, 34, 14)[(phase + seed % 2) % 4]
        t += rng.expovariate(rate / 1000)
        long = rng.random() < (0.08, 0.22, 0.37, 0.14)[phase]
        length = rng.choice(
            (8192, 16384, 32768, 65536) if long else (128, 256, 512, 1024)
        )
        yield Request(t, length, rng.choice((24, 48, 96, 160)), length)


def window(policy, seed):
    source = list(arrivals(seed))
    rng = random.Random(741 + seed)
    gap = 24 + 8 * (seed % 2)
    waiting = []
    active = []
    index = 0
    now = last = 0
    iteration = 0
    while index < len(source) or waiting or active:
        if not waiting and not active:
            now = max(now, source[index].at)
        while index < len(source) and source[index].at <= now:
            waiting.append(source[index])
            index += 1
        context = sum(r.prompt + r.generated for r in active)
        cost = 2.1 + 0.12 * len(active) + context * 0.000018
        info = dict(active=len(active), queued=len(waiting))
        chunk = 0
        selected = None
        if waiting and len(active) < 48:

            def priority(r, info=info, now=now):
                return policy["priority"](
                    dict(
                        info,
                        wait=now - r.at,
                        prompt=r.prompt,
                        remaining=r.remaining,
                        slack=r.at + r.deadline - now,
                    )
                )

            selected = min(waiting, key=priority)
            budget = policy["chunk"](
                dict(
                    info,
                    context=context,
                    pressure=context / 131072,
                    gap=gap,
                    cost=cost,
                    last=last,
                    wait=now - selected.at,
                    remaining=selected.remaining,
                )
            )
            chunk = min(selected.remaining, max(64, min(8192, int(budget) // 64 * 64)))
        iteration += 1
        jitter = rng.random() * 1.2 + (7 if iteration % 41 == 0 else 0)
        last = cost + chunk * (0.0065 + 0.001 * (seed % 3)) + jitter
        now += last
        for r in active:
            r.worst = max(r.worst, last)
            r.generated += 1
        active = [r for r in active if r.generated < r.output]
        if selected:
            selected.remaining -= chunk
            if selected.remaining == 0:
                selected.first = now - selected.at
                selected.generated = 1
                active.append(selected)
                waiting.remove(selected)
    return [
        (int(r.prompt >= 8192), r.first <= r.deadline and r.worst <= gap)
        for r in source
    ]


def replay(policy, seeds):
    for seed in seeds:
        yield window(policy, seed)
