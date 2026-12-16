# Checking a paged attention kernel

The [kernel team](../configs/kernels.yaml) has three roles. The inference engineer studies the algorithm and the timing results. The CUDA engineer implements the kernel. The formal verification engineer checks mathematical claims and examines the exact PTX submitted to the driver. All three use the same [paged attention task](../tasks/paged-attention/instruction.md).

## What a result means

| Evidence | Claim | Hardware |
| --- | --- | --- |
| Lean index proof | A proposed address formula equals the reference for every index in its stated domain | CPU |
| Lean lemma | A specified page, head, address bound or exact weighted-average identity holds | CPU |
| Lachesis signature check | The saved PTX decodes and the entry has six 8-byte arguments and one 4-byte argument | CPU |
| GPU evaluation | The kernel matches the reference on the tested cases, preserves inputs and meets the timing thresholds | One CUDA GPU |

Only the GPU evaluation can improve the standings. The mathematical checks concern expressions supplied to Lean. They leave open whether the compiled kernel uses those expressions, avoids integer overflow, synchronizes safely and stays within a floating-point error bound. Every partial check reports `kernel_correctness: false`.

## Check the math on CPU

Install [elan](https://github.com/leanprover/elan) and make sure `lake` is on your path. From the repository root, run the following commands.

```sh
scripts/prepare-lachesis.sh --math
uv run arena proof goals
uv run arena proof lemma page omega
uv run arena proof index 'p*2048 + (t%16)*128 + (h//4)*64 + lane'
```

The proposed formula addresses an element by physical page, token within that page, KV head and channel. Changing `h//4` to `h//2` sends query head 2 to KV head 1 when it belongs to head 0. Lean rejects that formula. An unsuccessful proof in general can also mean the tactic was insufficient. Inspect the returned statement and diagnostics.

With Agent Swarm checked out alongside this repository, run `uv run --with-editable ../agent-swarm python -m tests.integration.smoke_kernels --lean` to exercise both cases through the verification role without starting a model session.

## Check a compiled build on CPU

```sh
scripts/prepare-lachesis.sh
uv run arena proof smoke
uv run arena proof compile attention.cu --arch 90 --out runs/probe
uv run arena proof check runs/probe
```

The full setup builds the required modules from the [pinned Lachesis project](https://github.com/builtin-pb/lachesis/tree/bff6b9f7802ff73a7f4776241f99f93f0fa5f50b/Lachesis) under `runs/lachesis`. Allow time and disk space for the first build. Set `ARENA_LACHESIS` to reuse an existing clean Lean project directory containing `lakefile.toml`. The smoke test audits the upstream guarded-store example. Its scope is limited to that example.

Use `compile` only with your own trusted source. [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) can emit PTX without a GPU. It needs the compiler library and headers. The defaults are `libnvrtc.so.12` and `/usr/local/cuda/include`. Override them with `ARENA_NVRTC` and `ARENA_CUDA_INCLUDES` (colon-separated paths on Linux). Choose the target compute capability for the intended GPU. To inspect an existing Harbor build, skip compilation and point `check` at its verifier output directory.

The verifier saves the source, compiler options, source and PTX hashes, and the PTX loaded by [CuPy](https://docs.cupy.dev/en/v13.6.0/reference/generated/cupy.RawModule.html). The signature check uses Lean's native computation and trusts its compiler. Unsupported instructions can prevent decoding. The driver still translates PTX to device instructions. See the [model assumptions](https://github.com/builtin-pb/lachesis/blob/bff6b9f7802ff73a7f4776241f99f93f0fa5f50b/DETAILS.md).

## Run the team

Use a dedicated disposable GPU worker with Docker and the NVIDIA container runtime. Keep credentials and unrelated workloads off that worker. The controller needs the Lean setup above and access to that Docker daemon. Run these commands on the controller with the worker selected as the Docker context. The first command builds the image there.

```sh
scripts/build-image.sh gpu
export ARENA_KERNEL_ROOT="$PWD/runs/kernel-1/builds"
uv run --with-editable ../agent-swarm swarm check configs/kernels.yaml
uv run --with-editable ../agent-swarm swarm run configs/kernels.yaml --state runs/kernel-1
```

The configuration check validates the team. The run uses your accounts continuously. GPU evaluations run one at a time on device 0 to avoid timing interference. Use a fresh private directory for each run. Each trial records its timing samples beside the build. The tools accept a restricted index language and a fixed set of tactics. They save math checks under `math/` and signature checks with the corresponding build. Agents can inspect PTX by build ID.

A full correctness result would need a separate theorem about the specific decoded program, its allowed inputs and launches, all permitted thread executions and a numerical error bound. Publish the exact build, assumptions, proofs and hardware measurements together when making such a claim.
