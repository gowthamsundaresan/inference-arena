# Adaptive scheduling

Schedule mixed prompt lengths while protecting time to first token and the longest gap in every output stream. At each iteration the lowest priority gets the next prefill chunk. wait is age in ms, prompt and remaining are input tokens, slack is first-token time left in ms, active counts decoding streams and queued counts unfinished prompts. chunk is the token budget (64 to 8192 in steps of 64). context is the total active context in tokens, pressure is context / 131072, gap is the stream limit in ms, cost is predicted decode-only ms, last is previous iteration ms. All active streams advance every iteration. First token deadlines are 240 ms for short and 1200 ms for long prompts. The per-window streaming gap cap is 24 or 32 ms. Every request counts. The score balances short and long requests. Submit a JSON object of numeric expression strings. Each expression supports its listed variables, decimal constants, + - * /, comparisons, min(a,b), max(a,b), abs(x), and Python's a if test else b. Division near zero returns zero. Results saturate at +/-1e9. Limit 320 characters and 80 AST nodes per field. Fields and variables {"priority": "wait prompt remaining slack active queued", "chunk": "active queued context pressure gap cost last wait remaining"}. Maximize the harmonic mean of on-time rates in the two groups. Each submission replays eight fixed windows on CPU. Timing is simulated. Ties lose.

Write the complete policy to `/logs/artifacts/candidate.json`. Inspect the reference implementations and try a policy with the commands below.

```sh
python -m inference_arena.frontier.cli scheduling
python -m inference_arena.frontier.cli scheduling --split train --candidate /logs/artifacts/candidate.json
```

The independent verifier scores the league split. Reward is the balanced on-time fraction if it strictly beats the strongest baseline on that split, otherwise zero. Invalid policies earn zero. No GPU measurements are involved.
