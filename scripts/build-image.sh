#!/bin/sh
# Stage only the simulator and package. Never send local runs to Docker.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [ -n "${BLIS_LINUX:-}" ]; then
    install -m 755 "$BLIS_LINUX" "$tmp/blis"
elif [ "$(uname -s)" = Linux ] && [ -x runs/blis ]; then
    install -m 755 runs/blis "$tmp/blis"
else
    GOOS=linux scripts/build-blis.sh "$tmp/blis"
fi
cp -R src/inference_arena "$tmp/"
find "$tmp" -type d -name __pycache__ -prune -exec rm -rf {} +
cp docker/Simulator.Dockerfile "$tmp/Dockerfile"
docker build -t inference-arena-sim:0.26.0-v1 "$tmp"
