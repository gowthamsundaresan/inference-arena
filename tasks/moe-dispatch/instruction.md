# Expert dispatch on two GPUs

Schedule a fixed top-two mixture-of-experts layer on two peer-accessible CUDA GPUs. Inputs originate on GPU 0. Eight experts have identical replicas on both devices. Each expert applies a 1024 by 2048 projection, SiLU and a 2048 by 1024 projection. The router and weights are frozen. Every token receives the mean of its two selected outputs. No dropping or rerouting is allowed.

Submit `/logs/artifacts/candidate.json` with expressions for priority and rank. The lowest priority expert is scheduled first. For each expert the GPU with the lowest rank wins, breaking ties in favor of GPU 0. expert is the ID from 0 to 7, tokens the number routed to this expert, and batch the input token count. gpu is 0 or 1, load is tokens assigned so far, jobs is the number of assigned experts, and home is 1 on the expert’s default device (expert modulo two).

Inputs range from 32 to 1,024 tokens with changing expert skew. The timer includes policy evaluation, indexing, device transfers, computation, gathering and synchronization. Beat the fastest of static placement, greedy balancing and running locally on GPU 0 for each case. This is a layer benchmark.

Submit a JSON object of numeric expression strings. Each expression supports its listed variables, decimal constants, + - * /, comparisons, min(a,b), max(a,b), abs(x), and Python's a if test else b. Division near zero returns zero. Results saturate at +/-1e9. Limit 320 characters and 80 AST nodes per field.

Available fields and variables

- priority — expert tokens batch
- rank — expert tokens batch gpu load jobs home

The verifier runs four warmups and nine interleaved timing samples per case. The geometric mean of baseline time divided by candidate time must exceed 1.02 and no case may fall below 0.95. Reward is one minus the reciprocal of the geometric mean if both tests pass, otherwise zero. Outputs must match the reference within absolute tolerance 0.002 and relative tolerance 0.005. Missing GPUs are an infrastructure error.
