#!/bin/sh
set -eu
mkdir -p /logs/artifacts
echo '{"max_num_batched_tokens": 8192, "max_num_seqs": 512, "gpu_memory_utilization": 0.95, "enable_prefix_caching": true}' > /logs/artifacts/candidate.json
