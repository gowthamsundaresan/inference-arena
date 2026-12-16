# Inference Arena

Five [Harbor](https://docs.harborframework.com/tasks/overview) tasks for optimizing LLM inference. Design an online serving policy, write a CUDA attention kernel or schedule expert computation across devices. Each task includes a verifier and reproducible comparison methods.

| Task | Decision | Evaluation | Hardware |
| --- | --- | --- | --- |
| [Adaptive scheduling](tasks/scheduling) | Which prompt runs next and how much to process | First-token deadline and worst streaming pause | CPU |
| [KV routing](tasks/kv-routing) | Reuse locally, transfer state or recompute | First-token deadline under changing network load | CPU |
| [Speculative decoding](tasks/speculation) | How many tokens to draft per live sequence | Completion deadline and streaming pauses | CPU |
| [Paged attention](tasks/paged-attention) | How to compute attention over fragmented and shared pages | Numerical agreement and decode kernel time | 1 CUDA GPU |
| [MoE dispatch](tasks/moe-dispatch) | Where and in what order to run each expert | Numerical agreement and two-device layer time | 2 peer-accessible CUDA GPUs |

**CPU tasks model timing.** They can screen policies before hardware testing. GPU tasks measure individual operators or layers. A serving speedup requires a separate end-to-end experiment. See [methods and limitations](docs/research.md).

## Try a CPU task

Install [uv](https://docs.astral.sh/uv/), then run these commands from the repository root. The fetch step verifies two public Mooncake traces and keeps them under `runs/inputs/`.

```sh
uv sync --locked
uv run arena bench fetch
uv run arena bench scheduling
```

The last command prints the available policy fields, reference implementations and their scores. Copy a reference policy into `runs/candidate.json` and edit its expressions. Evaluate the same candidate on three sets of traffic.

```sh
uv run arena bench scheduling --split train --candidate runs/candidate.json
uv run arena bench scheduling --split league --candidate runs/candidate.json
uv run arena bench scheduling --split transfer --candidate runs/candidate.json
```

Use `train` for development and `league` for competition. Freeze the candidate before checking `transfer`. All splits are public. The score is the harmonic mean of two groups’ on-time rates, rounded down to parts per million. The verifier counts every offered request. A tie earns zero reward.

## Run with Harbor

Build the image on the Docker host. Choose one task path and an installed [Harbor agent](https://docs.harborframework.com/agents). Each verifier runs separately from the agent.

```sh
scripts/build-image.sh cpu
uv run --no-project --python 3.13 --with harbor==0.28.0 harbor run -p tasks/scheduling -a codex -o runs/harbor
```

For GPU tasks, use `scripts/build-image.sh gpu` on a CUDA host with the NVIDIA container runtime. Run untrusted CUDA submissions on disposable isolated workers without credentials or other tenants. Missing devices invalidate the run. Review each task’s input contract and timing rules before submitting.

## Run with Agent Swarm

The [league configuration](configs/league.yaml) runs the three CPU tasks only. Clone [Agent Swarm](https://github.com/gowthamsundaresan/agent-swarm) alongside this checkout. Select models available to your accounts before starting.

```sh
uv run --with-editable ../agent-swarm swarm check configs/league.yaml
uv run --with-editable ../agent-swarm swarm run configs/league.yaml --state runs/league-1
```

The second command uses your accounts continuously. Open <http://127.0.0.1:8790> for the dashboard. A candidate must strictly beat the current winner. Each win raises the target. Reuse a state directory to resume, or choose a new one to start from the baselines.

For a remote deployment, run `uv run swarm setup my-runner --repo ../inference-arena` from the Agent Swarm checkout. Setup fetches the pinned inputs automatically. The server stores each run under `~/.local/share/agent-swarm/runs/<name>/`.

The optional [paged attention team](docs/verification.md) pairs inference and CUDA engineers with a formal verification engineer. Lean checks run on CPU. Timing requires a GPU.

## Reproducibility

The repository contains tasks, controls, input definitions and verifiers. Run histories, solutions, local charts and experiment reports stay in the run directory. The private report refreshes after each verified improvement. Benchmark execution leaves tracked files untouched.

- [Benchmark design and sources](docs/research.md)
- [Measure an independent vLLM endpoint](docs/hardware.md)
- [Generate the Harbor task directories](scripts/render-tasks.py)

```sh
uv run python -m unittest discover -s tests -q
uv run --with-editable ../agent-swarm python -m tests.integration.smoke_league
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
```

Use `git config core.hooksPath .githooks` to enforce the repository’s no-comments rule on staged files. The test suite also checks tracked files.
