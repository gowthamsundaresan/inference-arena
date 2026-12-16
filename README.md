# Inference Arena

How many requests can an inference server finish on time when traffic changes over an hour?

Five [Harbor tasks](tasks/) replay the same seeded traffic for every candidate. Tune batching, concurrency, memory use and prefix caching. Run one experiment yourself or let [Agent Swarm](https://github.com/gowthamsundaresan/agent-swarm) search for improvements. The league starts from the best verified settings for each workload.

**The results below are CPU simulations.** No GPU measurements have been collected. [BLIS](https://github.com/inference-sim/inference-sim/tree/v0.26.0) models vLLM serving Llama 3.1 8B Instruct on an H100. It estimates timing and assumes correct output. Use the [hardware guide](docs/hardware.md) to check actual tokens and latency on a live server.

The [competitive baseline](#workloads-and-scoring) is a reproducible tuning exercise on fixed traces. A win here establishes a better configuration for that replay. See the [five proposed inference research tasks](docs/research.md) for experiments that go beyond configuration search.

## Simulated results

![Baseline and best simulated on-time rate for each workload](docs/assets/results.svg)

| Workload | Winning team | Baseline | Best | Lift |
| --- | --- | ---: | ---: | ---: |
| [Burst](tasks/burst) | — | 100.000% | 100.000% | — |
| [Long tail](tasks/long-tail) | — | 98.027% | 98.027% | — |
| [Cache churn](tasks/cache-churn) | Nova | 28.818% | 28.895% | +0.077 pp |
| [Long decode](tasks/long-decode) | — | 58.111% | 58.111% | — |
| [Shift](tasks/shift) | Helix | 78.637% | 78.698% | +0.061 pp |

Solution revision `e637125fa02ed89e4fb84c98e3770436bd90c744`

[Merge log](docs/merges.md) · 4 verified improvements

## Run an experiment

Install [uv](https://docs.astral.sh/uv/), Git and Go with automatic toolchain downloads enabled. The build script checks the BLIS revision before compiling it. Run from the repository root.

```sh
uv sync --locked
scripts/build-blis.sh
uv run arena simulate burst
uv run arena simulate burst --settings '{"max_num_seqs":512}'
```

The first run uses the [reference settings](src/inference_arena/simulation/scenario.yaml). The second doubles the maximum number of concurrent sequences. Each run prints the number on time (`good`), total requests (`offered`), timeouts and first-token latency. Use `--out runs/result.json` to save a new result.

To check whether a candidate improves on fresh traffic, replay it alongside the tuned baseline. Both receive the same requests for each seed. This check is separate from the standings.

```sh
uv run python scripts/check-transfer.py shift --settings '{"max_num_batched_tokens":1024}' --seeds 43 44 45 46 47
```

## Workloads and scoring

![Hourly traffic for each workload, with requests, input tokens and output tokens per minute](docs/assets/traffic.svg)

| Task | Traffic during the hour | Original | Tuned |
| --- | --- | ---: | ---: |
| [burst](tasks/burst) | Two five-minute surges from 4 to 75 requests/s | 52,127 | 53,296 / 53,296 |
| [long-tail](tasks/long-tail) | About one in ten prompts has 8,192 to 24,576 tokens | 21,284 | 21,311 / 21,740 |
| [cache-churn](tasks/cache-churn) | Shared and unique prefixes with a five-minute lull | 6,311 | 6,356 / 22,056 |
| [long-decode](tasks/long-decode) | Long outputs with two peaks at 10 requests/s | 6,083 | 7,046 / 12,125 |
| [shift](tasks/shift) | Short requests, long prompts, then long outputs | 14,145 | 14,201 / 18,059 |

One point requires a first token within **1 second** of scheduled arrival, or **5 seconds** for inputs of at least 8,192 tokens. Each additional token must take at most **50 ms** on average. Queue time counts. Drops and timeouts earn zero.

The [baseline records](src/inference_arena/simulation/baselines/) use a batch budget of 8,192 tokens, 256 sequences, 90% GPU memory utilization and prefix caching. The [tuned records](src/inference_arena/simulation/baselines/competitive/) include the settings and counts for all 54 comparison replays. We replayed the previous winners and Harbor solutions. For each open workload we also tested 2,048, 8,192 and 9,216 batch tokens with 256 or 512 sequences and 90% or 95% memory, then retested the winner with caching off. Identical configurations ran once per workload. The batch range follows [vLLM’s tuning guidance](https://docs.vllm.ai/en/stable/configuration/optimization/). These are our own measurements in simulation.

Reproduce the comparison with `uv run python scripts/tune.py`. Use `uv run arena simulate shift --competitive` to replay one tuned configuration. Burst reached 100% and is closed for this round.

## Run with Harbor

With Docker running, build the shared simulator image once. Rebuild after changing the simulator. The following command runs the included reference answers without model accounts.

```sh
scripts/build-image.sh
uv run --no-project --python 3.13 --with harbor==0.28.0 harbor run -p tasks -a oracle -n 2 -o runs/harbor
```

Use `-p tasks/burst` for one workload. The agent submits a JSON configuration. A [separate verifier](https://docs.harborframework.com/tasks/separate-verifier) replays it from scratch. Harbor awards the fraction on time for a strict improvement over the baseline and zero otherwise.

The bundled tasks use the original settings so the examples have known solutions. Run `uv run python scripts/render-tasks.py --competitive` to generate the four open tasks in `runs/competitive-tasks/` with the league thresholds. These tasks have no supplied answers.

## Run with Agent Swarm

For a Linux server, run `uv run swarm setup my-runner --repo ../inference-arena` from the [Agent Swarm checkout](https://github.com/gowthamsundaresan/agent-swarm). Choose `configs/league.yaml`. The first setup needs Git and Go on the server to build BLIS. Later releases reuse the pinned binary. Setup saves a preview before starting any agents.

Clone Agent Swarm alongside this repository. Choose models available to your accounts in [configs/league.yaml](configs/league.yaml). The check loads all five problems without starting model sessions.

```sh
uv run --with-editable ../agent-swarm swarm check configs/league.yaml
```

**The next command uses your accounts continuously.** The league starts with five teams, each pairing an inference engineer and a kernel engineer. The orchestrator can scale up to 100 teams as resources allow. All active workers can run at once. Simulation capacity scales separately with CPU and memory. Teams stay on a workload until they win or it reaches 100%. Other teams can join them and read its public discussion. BLIS evaluates serving settings only. Custom CUDA kernels require hardware testing.

Every win raises the score to beat. The competition has no turn limit. Choose a new run directory to start from the tuned baselines or reuse a directory to resume. Open the dashboard at <http://127.0.0.1:8790>. Stop with Ctrl+C.

```sh
uv run --with-editable ../agent-swarm swarm run configs/league.yaml --state runs/competitive-1
```

Each run keeps its own standings, solution history, [dashboard](docs/assets/dashboard.png) data and live report. Open `runs/competitive-1/report/README.md` for the chart and merge log. On a server, look under `~/.local/share/agent-swarm/runs/<name>/report/`. Running a competition leaves the checkout clean.

To update the public snapshot, run the command below and review the diff before committing. Add `--replace` to switch histories. Only the selected standings, chart and merge log go into the checkout. The controller never pushes to GitHub.

```sh
uv run --with-editable ../agent-swarm python -m inference_arena.reporting.league runs/competitive-1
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
