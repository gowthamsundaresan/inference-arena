from pathlib import Path

from inference_arena.frontier.engine import CPU, describe
from inference_arena.frontier.gpu import DEVICES, DISPATCH
from inference_arena.frontier.policy import RULES

GPU_REWARD = """The verifier runs four warmups and nine interleaved timing samples per case. The geometric mean of baseline time divided by candidate time must exceed 1.02 and no case may fall below 0.95. Reward is one minus the reciprocal of the geometric mean if both tests pass, otherwise zero. Outputs must match the reference within absolute tolerance 0.002 and relative tolerance 0.005. Missing GPUs are an infrastructure error."""
ATTENTION = """# Paged decode attention

Write an NVRTC C++17 CUDA kernel in `/logs/artifacts/attention.cu`. Include `<cuda_fp16.h>` if needed.

```cuda
extern "C" __global__ void attention(const half* q, const half* k, const half* v, const int* table, const int* lengths, half* out, int pages)
```

Launch uses grid (batch, 8) and 128 threads per block. Each block computes the 64 output channels for sequence blockIdx.x and query head blockIdx.y. All arrays are contiguous in row-major order. q and out have shape [batch, 8, 64]. k and v have shape [batch * pages, 16, 2, 64]. The KV head is query head divided by four, rounded down. Logical token t uses page table[sequence, t / 16] and offset t % 16. The table shape is [batch, pages]. Pages may be fragmented or shared across sequences.

Attend to positions 0 through lengths[sequence] - 1. Use softmax over dot products scaled by 1/8. Produce FP16 outputs, leave all inputs unchanged, and support partial pages. Tests cover mixed lengths from 17 through 16,384 tokens, shared prefixes and unshared pages. Beat PyTorch scaled dot product attention including its page gather. Compilation and input preparation are excluded. This measures a decode operator, not end-to-end serving.
"""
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
            f"FROM inference-arena-{kind}:v1\nWORKDIR /app\n"
        )
        test = path / "tests/test.sh"
        test.write_text(
            f"#!/bin/sh\nset -eu\nexec python -I -m inference_arena.harbor.frontier {name}\n"
        )
        test.chmod(0o755)


if __name__ == "__main__":
    render(Path("tasks"))
