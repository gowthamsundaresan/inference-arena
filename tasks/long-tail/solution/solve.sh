#!/bin/sh
set -eu
mkdir -p /logs/artifacts
echo '{"max_num_batched_tokens": 9216, "max_num_seqs": 256, "gpu_memory_utilization": 0.9, "enable_prefix_caching": true}' > /logs/artifacts/candidate.json
