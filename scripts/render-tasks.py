import argparse
import json
from pathlib import Path

from inference_arena.simulation.blis import DEFAULTS, OPTIONS, validate
from inference_arena.simulation.runner import reference
from inference_arena.workload import MIXES

TASK = """schema_version = "1.4"

[verifier]
environment_mode = "separate"
timeout_sec = 960.0

[agent]
timeout_sec = 900.0

[environment]
cpus = 2
memory_mb = 8192
"""
IMAGE = "inference-arena-sim:0.26.0-v2"
ANSWERS = {
    "long-tail": {"max_num_batched_tokens": 9216},
    "burst": {"max_num_seqs": 512},
    "cache-churn": {"max_num_seqs": 512, "gpu_memory_utilization": 0.95},
    "long-decode": {"max_num_seqs": 512, "gpu_memory_utilization": 0.95},
    "shift": {"max_num_batched_tokens": 512},
}


def render(root, *, competitive=False):
    flag = " --competitive" if competitive else ""
    options = "\n".join(f"- `{k}` — `{json.dumps(v)}`" for k, v in OPTIONS.items())
    for name, mix in MIXES.items():
        base = reference(name, competitive=competitive)
        if competitive and base["good"] == base["offered"]:
            continue
        task = root / name
        for sub in ("tests", "environment"):
            (task / sub).mkdir(parents=True, exist_ok=True)
        (task / "task.toml").write_text(TASK)
        (task / "environment/Dockerfile").write_text(f"FROM {IMAGE}\nWORKDIR /app\n")
        (task / "instruction.md").write_text(f"""# Tune serving for {name}

{mix}

Choose settings for one hour of simulated vLLM traffic on Llama 3.1 8B Instruct
with one H100. BLIS runs on the CPU and assumes every generated token is correct.

Beat **{base["good"]:,} of {base["offered"]:,}** requests on time. The first token must arrive within
one second of scheduled arrival, or five seconds for at least 8,192 input tokens.
Additional tokens must average at most 50 ms each. Timeouts and drops earn zero.
Your reward is the fraction on time if you strictly improve, and zero otherwise.

Choose one value for each field.

{options}

Run a trial with the reference settings below. Edit the values to try alternatives.

```sh
python -m inference_arena.simulation.runner {name}{flag} --settings '{json.dumps(base["settings"])}'
```

Write the complete four-field JSON object to `/logs/artifacts/candidate.json`.
A separate verifier replays the fixed hour with your settings.
""")
        test = task / "tests/test.sh"
        test.write_text(
            f"#!/bin/sh\nset -eu\nexec python -I -m inference_arena.harbor.simulated {name}{flag}\n"
        )
        test.chmod(0o755)
        if not competitive and name in ANSWERS:
            config = DEFAULTS | ANSWERS[name]
            validate(config)
            solution = task / "solution/solve.sh"
            solution.parent.mkdir(exist_ok=True)
            solution.write_text(
                "#!/bin/sh\nset -eu\nmkdir -p /logs/artifacts\n"
                f"echo '{json.dumps(config)}' > /logs/artifacts/candidate.json\n"
            )
            solution.chmod(0o755)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--competitive", action="store_true")
    args = parser.parse_args()
    render(
        Path("runs/competitive-tasks" if args.competitive else "tasks"),
        competitive=args.competitive,
    )
