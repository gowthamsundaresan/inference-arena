# Benchmark methods

Inference Arena measures five decisions at different layers of an inference system. Compare candidates within a task. Scores across tasks have different meanings.

## CPU policy replays

The [policy interpreter](../src/inference_arena/frontier/policy.py) accepts bounded arithmetic, comparisons and conditional expressions over the named state variables. Policies cannot import code, read files, inspect future requests or submit timing records. The verifier owns the simulator and recomputes all scores. Expression execution time is excluded from simulated time.

A task has two groups. Let *a* and *b* be the fraction of all offered requests meeting every deadline in each group. Score is **2ab / (a + b)**, or zero when either group has no successes. The verifier truncates to six decimal places and compares against the best control on the same split. Agent Swarm also compares against the current winning policy. All comparisons are strict.

The [split definitions](../src/inference_arena/frontier/engine.py) specify six development windows, eight competition windows and eight transfer windows. For a publication, add independently held data after freezing the policy. Repeated optimization against a public transfer split can overfit it.

### Adaptive scheduling

Each window has 140 arrivals in four phases. Prompts range from 128 to 65,536 tokens. Policies rank waiting prompts and set a prefill budget on every iteration. The simulator advances all active decode streams, charges the selected prefill chunk, and adds seeded jitter and periodic delays. A request fails if it misses the first-token deadline or if any streaming gap exceeds the window limit. Short and long requests form the two scoring groups.

[Controls and model](../src/inference_arena/frontier/scheduling.py) include arrival order, shortest remaining prompt, earliest deadline and a budget with reserved time for decoding. These are local reference implementations. [SLOWeave](https://arxiv.org/abs/2609.07883) and [Reservoir](https://arxiv.org/abs/2612.10091) provide research context. The cost coefficients are illustrative and require calibration before making hardware claims.

### KV routing

The [replay](../src/inference_arena/frontier/routing.py) loads the conversation and tool-agent traces from [Mooncake’s FAST ’25 release](https://github.com/kvcache-ai/Mooncake/blob/3cca71daccf2a7afb8fe3f0295358f70e3a69fdb/FAST25-release/README.md). These are the scoring groups. Files are pinned by commit and SHA-256. Each window samples 420 consecutive requests. Development and league windows use disjoint ranges in the first half, and transfer uses the second half.

Three modeled workers have finite prefix caches. Only complete 512-token blocks count toward reuse. After each prefill, the policy can admit the prompt. Eviction removes older suffixes before their ancestors. Arrivals are accelerated and a shared link slows midway through each window. Policies see a queue estimate based on a fixed output-length forecast. Actual output lengths determine simulated occupancy. Compare least-queued, locality-aware, transfer-aware and load-aware routing. The simulation assumes a prefix present at dispatch can be reserved until use. It omits migration failures and physical memory fragmentation. See [NetKV](https://arxiv.org/abs/2606.03910) and [KVLearn](https://arxiv.org/abs/2610.28637).

### Speculative decoding

The [input fixture](../src/inference_arena/frontier/data/drafts.json) contains token agreement bits and target sequence hashes for 48 code, prose and structured prompts. Greedy continuations come from [SmolLM2 360M Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/tree/a10cc1512eabd3dde888204e902eca88bddb4951). At each target prefix, the [135M drafter](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) predicts the next token. A contiguous run of matches is exactly the accepted greedy draft prefix until the first disagreement. Verification then emits the target correction or a bonus token, bounded by the recorded length.

[Replay](../src/inference_arena/frontier/speculation.py) charges all proposed tokens, including rejected work, and models contention from the longest draft in the batch. Policies only observe checked matches. The groups are light and heavy arrival windows. Prompt topics are disjoint across splits. Controls include no speculation, fixed depths, a load-based rule and an acceptance-based rule. This protocol covers greedy verification only. It cannot establish sampling equivalence, a new drafter’s accuracy or real GPU throughput.

To regenerate the fixture from the repository root, use an environment with PyTorch 2.8.0 CPU, Transformers 4.57.3 and NumPy 2.3.5. The script pins model revisions. Model downloads and generated inputs stay outside Git. Exact greedy tokens may vary across numerical backends.

```sh
mkdir -p runs/recording
cd runs/recording
uv run --no-project --python 3.13 --with torch==2.8.0 --with transformers==4.57.3 --with numpy==2.3.5 python ../../scripts/record-drafts.py
```

## GPU microbenchmarks

The [GPU verifier](../src/inference_arena/frontier/gpu.py) checks numerical agreement on every repetition, synchronizes devices, interleaves execution order and compares median times after warmup. The geometric mean speedup must exceed 1.02 and every case must reach at least 0.95. A passing candidate earns one minus the reciprocal of its speedup. Run on dedicated hardware with fixed clocks and record the driver, device and image versions.

- [Paged attention](../tasks/paged-attention) accepts a CUDA kernel for grouped-query decode. The reference gathers pages and calls PyTorch scaled dot product attention. Compare against production paged implementations such as [FlashInfer](https://docs.flashinfer.ai/api/attention.html) before claiming a state-of-the-art improvement.
- [MoE dispatch](../tasks/moe-dispatch) evaluates a placement and ordering policy for a replicated, two-device expert layer with fixed top-two routing. Transfer and combination are timed. Static placement, greedy balancing and local execution compete as controls. This isolates a single layer. A production test should include larger models and optimized communication such as [DeepEP](https://github.com/deepseek-ai/DeepEP).

## From a benchmark win to a serving result

Freeze the model, output contract, engine, accelerator count, tuning budget and service deadlines. Randomize baseline and candidate order over independent traffic windows. Include queueing and dropped work. Check latency separately for each traffic class and report failures as well as improvements. Measure correct on-time requests per GPU-second and confidence intervals on paired differences. Use the [hardware guide](hardware.md) for a separate endpoint experiment. The endpoint client does not install these policies or CUDA kernels into a serving engine.
