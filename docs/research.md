# Five open experiments in LLM inference

These are proposed research tasks. The [current league](../configs/league.yaml) validates the search and scoring pipeline on four serving settings. These experiments would let a team change the serving algorithm or kernel. Each must improve end-to-end inference against tuned implementations on the same hardware.

## 1. Keep generation smooth while long prompts arrive

**Can the scheduler start more long requests without making already streaming answers stall?** A 100 ms stall followed by several fast tokens can pass an average latency check. The user still experiences the stall.

Let teams implement the scheduling decision made on every engine iteration. They can choose which prompts to admit, how much to process and which sequences to advance. They see queue ages, prompt sizes, cache occupancy and past iteration times. Future arrivals and final output lengths stay hidden. Charge the time spent making decisions.

- Mix interactive streams with 8K–128K prompts. Vary burst timing, prefix reuse and the share of long generations independently. Include sustained overload and recovery.
- Compare tuned vLLM chunked prefill, a controller that protects the earliest token deadline, and a controller that carries forward unused time with a cap on stalls. [SLOWeave](https://arxiv.org/abs/2609.07883) and [Reservoir](https://arxiv.org/abs/2612.10091) describe the latter two approaches.
- Maximize correct requests meeting first-token and streaming deadlines per GPU-second. Enforce separate short- and long-request completion floors. Record the longest gap per stream and recovery time after bursts.
- **Decisive test** — add unpredictable host delays and change the mix halfway through a run. Does the policy still win when its iteration-time prediction is wrong?

Start here. CPU replay can check feasibility, causality and starvation. The current BLIS configuration only exposes static settings and aggregate timing. This task needs an iteration-level scheduler interface and per-token measurements in a real engine.

### First experiment

At a fixed model, precision and GPU count, find the highest sustained arrival rate at which both prompt classes meet their latency targets. Freeze the targets and search budget before tuning. Sweep load on both sides of saturation, then replay unseen bursts at the same rates. Report the capacity gain relative to the strongest passing baseline. A scheduler that merely delays long prompts fails the long-request guardrail.

The first candidate should predict the **tail** of iteration time for each proposed chunk using active context lengths, recent prediction errors and available KV blocks. Spend only the time left before the tightest streaming deadline. Compare with the same controller using mean cost, then remove the memory signal. Those two ablations distinguish an improvement in the prediction from an improvement in scheduling. Check a prefix of each replay twice with different future events and require identical decisions up to the split.

## 2. Choose when to move KV state and when to recompute it

**When does a cache hit on another worker cost more than a local miss?** A worker with the right prefix may be busy, and a transfer can delay other requests using the same link.

Give teams control over routing, prefix retention, transfer and recomputation. Let them choose colocated or split prefill and decode within a fixed accelerator budget. Account for memory on both ends, stale queue telemetry, transfer queues, role changes and failed transfers.

- Replay long shared prefixes, short unrelated requests and phases of network contention. Use [Mooncake’s timestamped traces](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md) for reuse patterns. Use [Copilot session timings](https://github.com/Azure/AzurePublicDataset/blob/master/GitHubCopilotCodingAgentDataset2026.md) separately for tool delays. Those timings cannot establish block identity.
- Compare colocated serving, the best fixed prefill/decode split, prefix-aware least-loaded routing and a network-cost-aware policy. Relevant work includes [NetKV](https://arxiv.org/abs/2606.03910), [KVLearn](https://arxiv.org/abs/2610.28637) and [FluidPD](https://arxiv.org/abs/2610.06917).
- **Decisive test** — hold the fleet size fixed and throttle a link midway through a trace. Require higher on-time throughput while bounding p99 time to first token. Report transfer bytes and recomputed tokens to explain the result.

CPU replay can eliminate obviously poor decisions. Validation requires multiple GPU workers and measured transfer costs.

## 3. Decide which requests deserve speculative decoding

**When only some requests benefit, how should one batch spend its verification budget?** A longer draft can accelerate one stream while slowing every other stream waiting for the target model.

Let the policy choose zero or more draft tokens per sequence and group verification work. Charge drafting, rejected tokens, padding, graph misses and additional KV memory. Freeze the target model, drafter and sampling contract.

- Alternate repetitive code, prose and unpredictable structured outputs under changing load. Change acceptance patterns without changing request rate, then change rate without changing the mix.
- Compare decoding without a drafter, the best fixed depth, [vLLM dynamic speculation](https://docs.vllm.ai/en/stable/features/speculative_decoding/dynamic_speculative_decoding/) and an acceptance-aware verifier. See [DSpark](https://arxiv.org/abs/2607.05147) and [workload-aware control](https://arxiv.org/abs/2612.00081).
- **Decisive test** — improve correct output tokens per GPU-second under a per-stream latency limit, including peak load. Count only target-approved output. Begin with deterministic greedy decoding and require token equality with the reference.

Recorded acceptance traces can exercise the controller. A live target and drafter must measure the cost of each decision.

## 4. Speed up paged attention on uneven batches

**Can a fused kernel share prefix reads without letting one very long request slow down the batch?** Decode batches can combine tiny contexts with long, fragmented ones. Repacking pages every step can erase the kernel gain.

Accept CUDA or Triton kernels and dispatch code. Vary sequence lengths, shared-prefix fan-out, page layout, partial final pages and batch composition. Charge layout conversion, planning, synchronization and temporary storage on every step that uses them.

- Compare the fastest compatible production backend for each shape, including [FlashInfer paged attention](https://docs.flashinfer.ai/api/attention.html) and [cascade attention](https://docs.flashinfer.ai/api/cascade.html). [PackInfer](https://arxiv.org/abs/2602.06072) motivates testing mixed lengths and prefix sharing together.
- Check attention outputs against a higher-precision reference on unseen shapes, including mask boundaries. Reject out-of-bounds reads, excessive workspace and changes to generated tokens in the deterministic serving check.
- **Decisive test** — show lower p99 time between tokens in the complete serving path at equal throughput. Report kernel timing separately. Repeat with no shared prefixes to expose dispatch overhead.

A GPU is required for performance evidence. CPU tests can generate adversarial layouts and reference outputs.

## 5. Reduce the slowest GPU’s work in mixture-of-experts decoding

**Can communication and expert computation overlap when the hot experts keep changing?** Moving experts to balance a burst may take longer than the burst itself.

Let teams change expert placement, replication within a fixed memory budget, dispatch order and overlap with grouped matrix multiplications. Freeze the router, selected experts, weights and precision. No token dropping or rerouting to cheaper experts.

- Replay real per-layer expert selections from a pinned model. Include correlated hot experts, sudden shifts and small decode batches. Test within a node and across nodes separately.
- Compare tuned [DeepEP](https://github.com/deepseek-ai/DeepEP) with grouped GEMM, engine load balancing and an overlapping implementation. [RankCast](https://arxiv.org/abs/2611.33542) and [GC-MoE](https://arxiv.org/abs/2611.04222) address different parts of this bottleneck.
- **Decisive test** — improve on-time tokens per GPU-second across shifts after charging replication, migration and synchronization. Report p99 step latency, the slowest rank and bytes moved. Reject gains that depend on knowing future routing decisions.

CPU traces can test placement and accounting. The overlap claim requires a multi-GPU machine with a documented interconnect.

## What earns a published result

1. **Freeze the comparison.** Record model and tokenizer revisions, engine commit, hardware, precision, workload generation, deadlines, resource limits and a tuning budget. Reproduce the strongest compatible control locally. Label reimplementations and unavailable baselines explicitly.
2. **Separate search from evaluation.** Agents see development traces. Freeze the candidate before testing unseen workload families, arrival rates and change points. Keep final traces out of worker images. A different random seed alone tests only one source of variation.
3. **Measure all offered work.** Dispatch against an external clock, include queue time and count late, dropped or wrong responses as failures. Enforce per-class service floors so a policy cannot win by starving expensive requests.
4. **Compare paired runs.** Randomize baseline and candidate order on the same machines. Use independent traffic windows as statistical units. Predeclare repetitions, a practically meaningful gain and allowed regressions. Require the lower confidence bound of the paired gain to clear the threshold and all guardrails to pass. Publish negative results too.
5. **Make the win reproducible.** Release the patch, commands, environment manifest, raw timing summaries and ablations. Show where the method loses. Keep simulator rankings separate from hardware results.

The existing [hardware comparison](hardware.md) checks output hashes and repeated measurements. The per-token, multi-GPU and statistical checks above are requirements for the proposed experiments.
