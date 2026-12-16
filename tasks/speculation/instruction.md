# Speculative decoding

Allocate verification work per sequence as batch pressure and draft accuracy change. Select integer draft depth 0..8 per stream on every step. batch is live sequence count, acceptance is a smoothed fraction of verified matches (initial 0.5), streak is the most recent accepted prefix length, previous is last depth, emitted is output length so far, backlog counts waiting streams. A mismatch emits the target correction. A fully accepted draft earns a target bonus when possible. All draft and verification work is charged. Score balances light and heavy arrival windows. Each stream has a 36 ms gap cap and a completion deadline of 8 ms per target token plus 65 ms including queueing. Model choices are fixed. Trace matches come from greedy SmolLM2 360M and 135M. Wall time is modeled. Submit a JSON object of numeric expression strings. Each expression supports its listed variables, decimal constants, + - * /, comparisons, min(a,b), max(a,b), abs(x), and Python's a if test else b. Division near zero returns zero. Results saturate at +/-1e9. Limit 320 characters and 80 AST nodes per field. Fields and variables {"depth": "batch acceptance streak previous emitted backlog"}. Maximize the harmonic mean of on-time rates in the two groups. Each submission replays eight fixed windows on CPU. Timing is simulated. Ties lose.

Write the complete policy to `/logs/artifacts/candidate.json`. Inspect the reference implementations and try a policy with the commands below.

```sh
python -m inference_arena.frontier.cli speculation
python -m inference_arena.frontier.cli speculation --split train --candidate /logs/artifacts/candidate.json
```

The independent verifier scores the league split. Reward is the balanced on-time fraction if it strictly beats the strongest baseline on that split, otherwise zero. Invalid policies earn zero. No GPU measurements are involved.
