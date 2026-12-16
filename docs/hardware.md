# Measure a live inference server

This optional client uses its own synthetic traffic profiles. It is independent of the five Harbor tasks. Run these commands from the [repository root](../README.md) after `uv sync --locked`. A live server is required for measurement. Only the integration checks at the end use synthetic timings.

Use an isolated, trusted vLLM server. The examples below assume the server listens on `http://127.0.0.1:8000/v1/completions`. Pass `--url` to change it. Use a private connection without a buffering proxy.

The client sends synthetic token IDs from 256 through 15,999. Choose a tokenizer where these are ordinary tokens and a context window of at least 24,832 tokens. The [vLLM completion API](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/openai/completion/protocol.py) must support streaming prompt and generated token IDs. These requests exercise serving behavior. They do not measure language understanding.

### 1. Record the expected output

Set `MODEL` to the served model name and `REVISION` to the exact checkpoint revision. Use the trusted default server for this step. Check streaming support with two requests first. The probe checks the response format and writes no score.

```sh
uv run arena replay probe burst --model "$MODEL" --revision "$REVISION"
```

Reference generation sends the entire trace without the one-hour spacing, with four requests in flight by default. It can take longer than an hour.

```sh
uv run arena replay reference burst --model "$MODEL" --revision "$REVISION" \
  --reference runs/burst-reference.json
```

Repeat the command to resume an interrupted reference. The client stores a hash of each greedy completion. During measurement it checks the returned prompt, counts the generated tokens and matches their full sequence against that hash. A single token difference loses the point. Numerical variation between batches can change valid outputs, so check the default mismatch rate before interpreting a speedup.

### 2. Measure the same hour with each setting

Set `HARDWARE` to the GPU model and count, and `ENGINE` to the serving build and image digest. The operator starts the server with each configuration. **The settings argument records what you started. It does not reconfigure the server.** Keep hardware, model, build, warm-up, and starting cache state consistent. Alternate defaults and alternatives to reduce drift.

```sh
uv run arena replay measure burst --model "$MODEL" --revision "$REVISION" \
  --reference runs/burst-reference.json --hardware "$HARDWARE" --engine "$ENGINE" \
  --out runs/default-1

```

Restart the server with `max_num_seqs` set to 64 before this example.

```sh
uv run arena replay measure burst --model "$MODEL" --revision "$REVISION" \
  --reference runs/burst-reference.json --hardware "$HARDWARE" --engine "$ENGINE" \
  --settings '{"max_num_seqs":64}' --out runs/tuned-1
```

Use fresh output directories for repeats 2 and 3. One comparison with three repeats of two configurations takes at least six GPU hours plus reference generation, warm-up, and restarts. One alternative is an example, and establishing a competitive standard baseline will require testing several conventional settings.

Each timed run writes one record per arrival in `observations.jsonl`. `run.json` appears only after every request has settled. The client records token arrival times relative to a monotonic clock. Timeouts start at the scheduled arrival and expire after 150 seconds. The client aborts if its own in-flight limit is reached. Increase `--capacity` only if the load generator has sufficient resources.

### 3. Compare the repeats

```sh
uv run arena compare --reference runs/burst-reference.json --out runs/comparison \
  runs/default-{1,2,3} runs/tuned-{1,2,3}
```

Open `runs/comparison/results.svg` to see each configuration’s median and range. `report.json` includes every repeat score. The provisional rule requires equal odd repeat counts of at least three. A win requires the lowest candidate score to exceed the highest default score. This conservative rule is a first screen for noisy results.

The comparison rejects changed or duplicated logs, missing requests, stream errors, mismatched experiments, and runs where the 99th percentile of dispatch delay exceeds 10 ms. Rejections and timeouts still count as missed requests. Keep the measurement process, settings metadata and logs under operator control. Hashes detect inconsistent files but cannot prove who ran the server.

### 4. Use the results in Harbor or Agent Swarm

A confirmed win produces `manifest.json`. The task builder uses the median run for each eligible choice. It leaves out apparent median improvements whose repeat ranges overlap the defaults. The chart retains all choices.

```sh
uv run arena bundle runs/comparison/manifest.json dist/burst
```

Harbor agents submit an integer choice ID. The [separate verifier](https://docs.harborframework.com/tasks/separate-verifier) returns the measured success fraction if the choice beats the baseline and zero otherwise. Keep the verifier and measurements outside agent workspaces.

For Agent Swarm, clone its repository alongside this one and edit the model names in [configs/measured.yaml](../configs/measured.yaml) for your accounts. The check loads the measured task without making model requests.

```sh
export ARENA_TASK="$PWD/dist/burst"
uv run --with-editable ../agent-swarm swarm check configs/measured.yaml
```

The following command uses your Claude Code and Codex accounts. Agents submit one choice ID in a list. The controller compares the successful request count against the current best and records strict improvements in its local solution repository.

```sh
uv run --with-editable ../agent-swarm swarm run configs/measured.yaml --state runs/swarm-burst
```

In measured mode, both integrations choose among recorded settings. Testing new settings or kernels on hardware requires a separate execution service.

## Check the integrations locally

These tests use synthetic observations and require no model accounts or GPU. The second command requires Docker and runs Harbor’s scripted answer in a disposable environment.

```sh
uv run --with-editable ../agent-swarm python -m tests.integration.smoke_swarm
uv run --with harbor==0.28.0 python -m tests.integration.smoke_harbor
```
