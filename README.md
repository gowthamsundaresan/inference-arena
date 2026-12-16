# Inference Arena

How many requests can an inference server finish on time when traffic changes over an hour?

Five [Harbor tasks](tasks/) replay the same seeded traffic for every candidate. Tune batching, concurrency, memory use and prefix caching. Run one experiment yourself or let [Agent Swarm](https://github.com/gowthamsundaresan/agent-swarm) search across all five workloads.

**The results below are CPU simulations.** No GPU measurements have been collected. [BLIS](https://github.com/inference-sim/inference-sim/tree/v0.26.0) models vLLM serving Llama 3.1 8B Instruct on an H100. It estimates timing and assumes correct output. Use the [hardware guide](docs/hardware.md) to check actual tokens and latency on a live server.

## Simulated results

![Baseline and best simulated on-time rate for each workload](docs/assets/results.svg)

| Workload | Winning team | Baseline | Best | Lift |
| --- | --- | ---: | ---: | ---: |
| [Burst](tasks/burst) | Atlas | 97.807% | 100.000% | +2.193 pp |
| [Long tail](tasks/long-tail) | Helix | 97.902% | 98.027% | +0.124 pp |
| [Cache churn](tasks/cache-churn) | Orbit | 28.614% | 28.818% | +0.204 pp |
| [Long decode](tasks/long-decode) | Helix | 50.169% | 58.062% | +7.893 pp |
| [Shift](tasks/shift) | Orbit | 78.327% | 78.609% | +0.282 pp |

Snapshot from 2026-12-16 17:06 UTC · Solution revision `aa2752433e`

[Merge log](docs/merges.md) · 6 verified improvements

## Run an experiment

Install [uv](https://docs.astral.sh/uv/), Git and Go with automatic toolchain downloads enabled. The build script checks the BLIS revision before compiling it. Run from the repository root.

```sh
uv sync --locked
scripts/build-blis.sh
uv run arena simulate burst
uv run arena simulate burst --settings '{"max_num_seqs":512}'
```

The first run uses the [reference settings](src/inference_arena/simulation/scenario.yaml). The second doubles the maximum number of concurrent sequences. Each run prints the number on time (`good`), total requests (`offered`), timeouts and first-token latency. Use `--out runs/result.json` to save a new result.

## Workloads and scoring

![Hourly traffic for each workload, with requests, input tokens and output tokens per minute](docs/assets/traffic.svg)

| Task | Traffic during the hour | On time | Share |
| --- | --- | ---: | ---: |
| [burst](tasks/burst) | Two five-minute surges from 4 to 75 requests/s | 52,127 / 53,296 | 97.81% |
| [long-tail](tasks/long-tail) | About one in ten prompts has 8,192 to 24,576 tokens | 21,284 / 21,740 | 97.90% |
| [cache-churn](tasks/cache-churn) | Shared and unique prefixes with a five-minute lull | 6,311 / 22,056 | 28.61% |
| [long-decode](tasks/long-decode) | Long outputs with two peaks at 10 requests/s | 6,083 / 12,125 | 50.17% |
| [shift](tasks/shift) | Short requests, long prompts, then long outputs | 14,145 / 18,059 | 78.33% |

One point requires a first token within **1 second** of scheduled arrival, or **5 seconds** for inputs of at least 8,192 tokens. Each additional token must take at most **50 ms** on average. Queue time counts. Drops and timeouts earn zero.

The [baseline records](src/inference_arena/simulation/baselines/) use a batch budget of 8,192 tokens, 256 sequences, 90% GPU memory utilization and prefix caching. These are fixed starting settings. The best setting for each workload remains open.

## Run with Harbor

With Docker running, build the shared simulator image once. Rebuild after changing the simulator. The following command runs the included reference answers without model accounts.

```sh
scripts/build-image.sh
uv run --no-project --python 3.13 --with harbor==0.28.0 harbor run -p tasks -a oracle -n 2 -o runs/harbor
```

Use `-p tasks/burst` for one workload. The agent submits a JSON configuration. A [separate verifier](https://docs.harborframework.com/tasks/separate-verifier) replays it from scratch. Harbor awards the fraction on time for a strict improvement over the baseline and zero otherwise.

## Run with Agent Swarm

For a Linux server, run `uv run swarm setup my-runner --repo ../inference-arena` from the [Agent Swarm checkout](https://github.com/gowthamsundaresan/agent-swarm). Choose `configs/league.yaml`. The first setup needs Git and Go on the server to build BLIS. Later releases reuse the pinned binary. Setup saves a preview before starting any agents.

Clone Agent Swarm alongside this repository. Choose models available to your accounts in [configs/league.yaml](configs/league.yaml). The check loads all five problems without starting model sessions.

```sh
uv run --with-editable ../agent-swarm swarm check configs/league.yaml
```

**The next command uses your accounts continuously.** The league starts with five teams, each pairing an inference engineer and a kernel engineer. The orchestrator can scale up to 100 teams as resources allow. All active workers can run at once. Simulation capacity scales separately with CPU and memory. Teams stay on a workload until they win or it reaches 100%. Other teams can join them and read its public discussion. BLIS evaluates serving settings only. Custom CUDA kernels require hardware testing.

Every published win refreshes the chart, standings and [merge log](docs/merges.md) in the checkout selected by `ARENA_REPORT_ROOT`. The [dashboard](docs/assets/dashboard.png) uses the same verified results. The log shows lift over the previous winner. The chart compares with the original baseline. The controller never pushes these files to a remote repository.

Open the dashboard at <http://127.0.0.1:8790>. Stop with Ctrl+C and use the same command to resume.

```sh
ARENA_REPORT_ROOT="$PWD" uv run --with-editable ../agent-swarm swarm run configs/league.yaml --state runs/league
```

For an eight-turn pilot, use [configs/simulation.yaml](configs/simulation.yaml) and a separate state directory. Set `ARENA_PROFILE` to select a workload. Set `ARENA_ARXIV=1` to let workers read recent arXiv abstracts on predefined topics.

## Development

```sh
uv run python -m unittest discover -s tests -q
uv run ruff check src tests scripts
uv run arena trace burst --write runs/traffic.jsonl
uv run python -m inference_arena.reporting.traffic
uv run python scripts/render-tasks.py
```

[Workloads and scoring](src/inference_arena/workload.py) are shared by simulation and hardware replay. The [task generator](scripts/render-tasks.py) keeps the five task directories in sync. Generated runs and local binaries stay under `runs/`.

Run `git config core.hooksPath .githooks` once per clone to check staged files before each commit. The tests also check for source comments and Python docstrings. Executable shebangs are allowed.

Run the [league integration check](tests/integration/smoke_league.py) with `uv run --with-editable ../agent-swarm python -m tests.integration.smoke_league`. It replays five scripted solutions in a temporary directory without model sessions or changes to the standings.
