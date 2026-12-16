# Inference Arena

How many requests can an inference server finish correctly and on time when the traffic changes over an hour?

This first version generates five repeatable traffic patterns, scores trusted replay logs, and builds [Harbor tasks](https://docs.harborframework.com/tasks/overview) that let agents choose among measured settings. **No GPU baseline has been measured yet.** The chart shows requests sent to a server. It contains no performance results.

![Five traffic profiles showing requests, input tokens and output tokens each minute](traffic.svg)

## Generate an hour of requests

Use Python 3.13. The generator, chart, scorer, and unit tests need only the standard library.

```sh
python3 arena.py burst --seed 42 --write runs/burst.jsonl
python3 plot.py
python3 -m unittest -v
```

The generator prints a SHA-256 digest and refuses to overwrite a file. Each line contains a request ID, its scheduled arrival in microseconds, input and output lengths, a shared prefix ID and length, and a seed for the remaining content. The prefix counts toward the input length. A replay client must generate identical tokens for identical prefix IDs and schedule arrivals independently of earlier responses.

| Profile | Pattern | What to look for |
| --- | --- | --- |
| `burst` | Two five-minute jumps from 4 to 40 requests per second, followed by quiet periods | How quickly the queue clears |
| `long-tail` | About one in ten prompts has 8,192 to 24,576 tokens | Whether long prompts delay short ones |
| `cache-churn` | Four shared prefixes, a stream of unique prefixes, five minutes of silence, then another cycle | How cache reuse changes under pressure |
| `long-decode` | Short prompts with 1,024 or 2,048 output tokens | Whether generation stays fast as requests overlap |
| `shift` | Three 20-minute phases dominated by short requests, long inputs, then long outputs | Whether one configuration can handle all three phases |

Rates are averages. Actual overload and cache pressure depend on the target hardware and model. The first GPU replay will calibrate those rates.

## Scoring

Each request earns one point if it passes the quality check, produces exactly the requested output length, and meets both timing limits. These provisional limits apply to all five workloads.

- The first token arrives within 1 second of scheduled arrival, or 5 seconds for prompts of at least 8,192 tokens. Queue time counts.
- From the first token to the last, each additional token takes at most 50 milliseconds on average.

The score is the count of successful requests. Divide by 3,600 to get successful requests per second, or by all offered requests for the success fraction. Rejections, timeouts, truncated answers, and missing records earn zero. Duplicate IDs and impossible timestamps invalidate the log. This follows the idea of measuring both stages of serving described in [DistServe](https://arxiv.org/abs/2401.09670).

The replay operator supplies one JSON record per request. A successful record has `id`, `status` set to `"ok"`, `first_us` and `last_us` relative to the replay start, `output_tokens`, and a boolean `quality_ok`. A failed record has `id` and a status of `"timeout"`, `"error"`, or `"rejected"`. Only use logs from a trusted measurement process. The scorer cannot establish their provenance.

```sh
python3 arena.py burst --seed 42 --score runs/default.jsonl
```

## Build a Harbor task

Measure the engine defaults and at least one alternative on the same machine, model revision, engine build, and exact trace. Save a manifest like the following alongside the observation files. Replace the placeholders with actual run details.

```json
{
  "profile": "burst",
  "seed": 42,
  "hardware": "<GPU and count>",
  "model": "<checkpoint and revision>",
  "engine": "<version and image digest>",
  "runs": [
    {"settings": {}, "trace_sha256": "<digest>", "observations": "default.jsonl"},
    {"settings": {"max_num_seqs": 64}, "trace_sha256": "<digest>", "observations": "tuned.jsonl"}
  ]
}
```

```sh
python3 bundle.py runs/manifest.json dist/burst
```

The builder requires a measured improvement over the defaults. The agent sees the configurations and the baseline score. It submits one integer choice. A [separate verifier](https://docs.harborframework.com/tasks/separate-verifier) returns the measured success fraction if the choice beats the baseline and zero otherwise. Keep the measurements and verifier outside the agent workspace.

To test the handoff with synthetic timestamps, start Docker and run the following command. The test uses Harbor’s scripted answer and requires no model account or GPU.

```sh
uv run --no-project --python 3.13 --with harbor==0.28.0 python smoke_harbor.py
```

## Next milestone

Build the timed GPU replay client and independent output checks. Compare engine defaults with a tuned standard configuration using repeated runs, then connect verified results to [Agent Swarm](https://github.com/gowthamsundaresan/agent-swarm). The current task supports previously measured settings only. New configurations and custom kernels will need isolated execution on real hardware.
