# Inference Arena

How many requests can an inference server finish correctly and on time when the traffic changes over an hour?

Generate five repeatable traffic patterns, replay them against vLLM, and compare serving settings on the same hardware. [Harbor](https://docs.harborframework.com/tasks/overview) and [Agent Swarm](https://github.com/gowthamsundaresan/agent-swarm) can use the same measured results. **No GPU baseline has been measured yet.** The chart shows requests sent to a server. It contains no performance results.

![Five traffic profiles showing requests, input tokens and output tokens each minute](traffic.svg)

## Generate an hour of requests

Use Python 3.13. Generating and plotting traffic needs only the standard library. Install [uv](https://docs.astral.sh/uv/) for the replay client and tests.

```sh
python3 arena.py burst --seed 42 --write runs/burst.jsonl
python3 plot.py
uv sync --locked
uv run python -m unittest -v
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

## Run a measured comparison

Use an isolated, trusted vLLM server. The examples below assume the server listens on `http://127.0.0.1:8000/v1/completions`. Pass `--url` to change it. Use a private connection without a buffering proxy.

The client sends synthetic token IDs from 256 through 15,999. Choose a tokenizer where these are ordinary tokens and a context window of at least 24,832 tokens. The [vLLM completion API](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/completion/protocol.py) must support streaming prompt and generated token IDs. These requests exercise serving behavior. They do not measure language understanding.

### 1. Record the expected output

Set `MODEL` to the served model name and `REVISION` to the exact checkpoint revision. Use the trusted default server for this step. Check streaming support with two requests first. The probe checks the response format and writes no score.

```sh
uv run python replay.py probe burst --model "$MODEL" --revision "$REVISION"
```

Reference generation sends the entire trace without the one-hour spacing, with four requests in flight by default. It can take longer than an hour.

```sh
uv run python replay.py reference burst --model "$MODEL" --revision "$REVISION" \
  --reference runs/burst-reference.json
```

Repeat the command to resume an interrupted reference. The client stores a hash of each greedy completion. During measurement it checks the returned prompt, counts the generated tokens and matches their full sequence against that hash. A single token difference loses the point. Numerical variation between batches can change valid outputs, so check the default mismatch rate before interpreting a speedup.

### 2. Measure the same hour with each setting

Set `HARDWARE` to the GPU model and count, and `ENGINE` to the serving build and image digest. The operator starts the server with each configuration. **The settings argument records what you started. It does not reconfigure the server.** Keep hardware, model, build, warm-up, and starting cache state consistent. Alternate defaults and alternatives to reduce drift.

```sh
uv run python replay.py measure burst --model "$MODEL" --revision "$REVISION" \
  --reference runs/burst-reference.json --hardware "$HARDWARE" --engine "$ENGINE" \
  --out runs/default-1

# Restart the server with max_num_seqs set to 64 before this example.
uv run python replay.py measure burst --model "$MODEL" --revision "$REVISION" \
  --reference runs/burst-reference.json --hardware "$HARDWARE" --engine "$ENGINE" \
  --settings '{"max_num_seqs":64}' --out runs/tuned-1
```

Use fresh output directories for repeats 2 and 3. One comparison with three repeats of two configurations takes at least six GPU hours plus reference generation, warm-up, and restarts. One alternative is an example, and establishing a competitive standard baseline will require testing several conventional settings.

Each timed run writes one record per arrival in `observations.jsonl`. `run.json` appears only after every request has settled. The client records token arrival times relative to a monotonic clock. Timeouts start at the scheduled arrival and expire after 150 seconds. The client aborts if its own in-flight limit is reached. Increase `--capacity` only if the load generator has sufficient resources.

### 3. Compare the repeats

```sh
uv run python compare.py --reference runs/burst-reference.json --out runs/comparison \
  runs/default-{1,2,3} runs/tuned-{1,2,3}
```

Open `runs/comparison/results.svg` to see each configuration’s median and range. `report.json` includes every repeat score. The provisional rule requires equal odd repeat counts of at least three. A win requires the lowest candidate score to exceed the highest default score. This conservative rule is a first screen for noisy results.

The comparison rejects changed or duplicated logs, missing requests, stream errors, mismatched experiments, and runs where the 99th percentile of dispatch delay exceeds 10 ms. Rejections and timeouts still count as missed requests. Keep the measurement process, settings metadata and logs under operator control. Hashes detect inconsistent files but cannot prove who ran the server.

### 4. Use the results in Harbor or Agent Swarm

A confirmed win produces `manifest.json`. The task builder uses the median run for each eligible choice. It leaves out apparent median improvements whose repeat ranges overlap the defaults. The chart retains all choices.

```sh
uv run python bundle.py runs/comparison/manifest.json dist/burst
```

Harbor agents submit an integer choice ID. The [separate verifier](https://docs.harborframework.com/tasks/separate-verifier) returns the measured success fraction if the choice beats the baseline and zero otherwise. Keep the verifier and measurements outside agent workspaces.

For Agent Swarm, clone its repository alongside this one and edit the model names in [swarm.yaml](swarm.yaml) for your accounts. The check loads the measured task without making model requests.

```sh
export ARENA_TASK="$PWD/dist/burst"
uv run --with ../agent-swarm swarm check swarm.yaml
```

The following command uses your Claude Code and Codex accounts. Agents submit one choice ID in a list. The controller compares the successful request count against the current best and records strict improvements in its local solution repository.

```sh
uv run --with ../agent-swarm swarm run swarm.yaml --state runs/swarm-burst
```

Both integrations currently choose among measured settings. Testing previously unseen configurations or custom kernels requires a separate GPU execution service.

## Check the integrations locally

These tests use synthetic observations and require no model accounts or GPU. The second command requires Docker and runs Harbor’s scripted answer in a disposable environment.

```sh
uv run --with ../agent-swarm python smoke_swarm.py
uv run --no-project --python 3.13 --with harbor==0.28.0 python smoke_harbor.py
```
