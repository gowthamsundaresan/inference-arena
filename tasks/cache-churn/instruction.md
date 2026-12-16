# Tune serving for cache-churn

Four hot 8192-token prefixes, then unique prefixes, five idle minutes, churn, then reuse.

Choose settings for one hour of simulated vLLM traffic on Llama 3.1 8B Instruct
with one H100. BLIS runs on the CPU and assumes every generated token is correct.

Beat **6,311 of 22,056** requests on time. The first token must arrive within
one second of scheduled arrival, or five seconds for at least 8,192 input tokens.
Additional tokens must average at most 50 ms each. Timeouts and drops earn zero.
Your reward is the fraction on time if you strictly improve, and zero otherwise.

Choose one value for each field.

- `max_num_batched_tokens` — `[8192, 512, 1024, 2048, 4096, 7168, 9216, 16384]`
- `max_num_seqs` — `[256, 8, 16, 32, 64, 128, 512]`
- `gpu_memory_utilization` — `[0.9, 0.7, 0.8, 0.95]`
- `enable_prefix_caching` — `[true, false]`

Run a trial with the reference settings below. Edit the values to try alternatives.

```sh
python -m inference_arena.simulation.runner cache-churn --settings '{"max_num_batched_tokens": 8192, "max_num_seqs": 256, "gpu_memory_utilization": 0.9, "enable_prefix_caching": true}'
```

Write the complete four-field JSON object to `/logs/artifacts/candidate.json`.
A separate verifier replays the fixed hour with your settings.
