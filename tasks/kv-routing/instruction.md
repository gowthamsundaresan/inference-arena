# KV routing

Route prompt processing across three workers, choosing local reuse, KV transfer or recomputation under changing link load. Minimize rank across all feasible worker and source pairs. queue is predicted worker wait, local is resident prefix tokens, remote is additional tokens copied from another cache (0 for local recomputation), transfer is copy time, link is shared link wait (0 when local), prefill is remaining compute time, decode estimates worker occupancy after prefill using a fixed 256-token forecast, pressure is resident fraction, tokens is input length, worker is 0..2. Times are ms. At prefill completion, retain > 0 admits the prompt into an LRU prefix cache. reused counts locally reused and copied tokens. First token must arrive within 175 ms plus 0.008 ms per input token. Score balances two Mooncake trace families. Arrivals are accelerated, with bandwidth changes mid-window. Transfer occupies a shared link, and can overlap worker wait. Submit a JSON object of numeric expression strings. Each expression supports its listed variables, decimal constants, + - * /, comparisons, min(a,b), max(a,b), abs(x), and Python's a if test else b. Division near zero returns zero. Results saturate at +/-1e9. Limit 320 characters and 80 AST nodes per field. Fields and variables {"rank": "queue local remote transfer link prefill decode pressure tokens worker", "retain": "tokens reused pressure queue"}. Maximize the harmonic mean of on-time rates in the two groups. Each submission replays eight fixed windows on CPU. Timing is simulated. Ties lose.

Write the complete policy to `/logs/artifacts/candidate.json`. Inspect the reference implementations and try a policy with the commands below.

```sh
python -m inference_arena.frontier.cli kv-routing
python -m inference_arena.frontier.cli kv-routing --split train --candidate /logs/artifacts/candidate.json
```

The independent verifier scores the league split. Reward is the balanced on-time fraction if it strictly beats the strongest baseline on that split, otherwise zero. Invalid policies earn zero. No GPU measurements are involved.
