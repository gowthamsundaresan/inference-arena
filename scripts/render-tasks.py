from pathlib import Path

from inference_arena.frontier.engine import CPU, describe
from inference_arena.frontier.gpu import DEVICES, DISPATCH
from inference_arena.frontier.policy import RULES
from inference_arena.verification.contract import ATTENTION, GPU_REWARD

MOE = """# Expert dispatch on two GPUs

Schedule a fixed top-two mixture-of-experts layer on two peer-accessible CUDA GPUs. Inputs originate on GPU 0. Eight experts have identical replicas on both devices. Each expert applies a 1024 by 2048 projection, SiLU and a 2048 by 1024 projection. The router and weights are frozen. Every token receives the mean of its two selected outputs. No dropping or rerouting is allowed.

Submit `/logs/artifacts/candidate.json` with expressions for priority and rank. The lowest priority expert is scheduled first. For each expert the GPU with the lowest rank wins, breaking ties in favor of GPU 0. expert is the ID from 0 to 7, tokens the number routed to this expert, and batch the input token count. gpu is 0 or 1, load is tokens assigned so far, jobs is the number of assigned experts, and home is 1 on the expert’s default device (expert modulo two).

Inputs range from 32 to 1,024 tokens with changing expert skew. The timer includes policy evaluation, indexing, device transfers, computation, gathering and synchronization. Beat the fastest of static placement, greedy balancing and running locally on GPU 0 for each case. This is a layer benchmark.
"""


def render(root):
    for name in (*CPU, *DEVICES):
        gpus = DEVICES.get(name, 0)
        kind = "gpu" if gpus else "cpu"
        path = root / name
        for folder in ("environment", "tests"):
            (path / folder).mkdir(parents=True, exist_ok=True)
        if gpus:
            text = (
                ATTENTION
                if gpus == 1
                else MOE
                + "\n"
                + RULES
                + "\n\nAvailable fields and variables\n\n"
                + "\n".join(f"- {k} — {v}" for k, v in DISPATCH.items())
                + "\n"
            )
            text += "\n" + GPU_REWARD + "\n"
        else:
            text = f"""# {CPU[name].TITLE}

{describe(name)}

Write the complete policy to `/logs/artifacts/candidate.json`. Inspect the reference implementations and try a policy with the commands below.

```sh
python -m inference_arena.frontier.cli {name}
python -m inference_arena.frontier.cli {name} --split train --candidate /logs/artifacts/candidate.json
```

The independent verifier scores the league split. Reward is the balanced on-time fraction if it strictly beats the strongest baseline on that split, otherwise zero. Invalid policies earn zero. No GPU measurements are involved.
"""
        (path / "instruction.md").write_text(text)
        (path / "task.toml").write_text(f"""schema_version = "1.4"

[verifier]
environment_mode = "separate"
timeout_sec = 600.0

[agent]
timeout_sec = 1800.0

[environment]
cpus = 2
memory_mb = {16384 if gpus else 2048}
gpus = {gpus}
""")
        (path / "environment/Dockerfile").write_text(
            f"FROM inference-arena-{kind}:v{2 if gpus else 1}\nWORKDIR /app\n"
        )
        test = path / "tests/test.sh"
        test.write_text(
            f"#!/bin/sh\nset -eu\nexec python -I -m inference_arena.harbor.frontier {name}\n"
        )
        test.chmod(0o755)


if __name__ == "__main__":
    render(Path("tasks"))
