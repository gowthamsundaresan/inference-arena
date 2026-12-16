#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cp -R src/inference_arena "$tmp/"
find "$tmp" -type d -name __pycache__ -prune -exec rm -rf {} +
case "${1:-cpu}" in
cpu)
    PYTHONPATH=src python3 -m inference_arena.frontier.cli fetch
    mkdir "$tmp/inputs"
    cp "${ARENA_INPUTS:-runs/inputs}/conversation.jsonl" "${ARENA_INPUTS:-runs/inputs}/toolagent.jsonl" "$tmp/inputs/"
    docker build -f docker/Simulator.Dockerfile -t inference-arena-cpu:v1 "$tmp"
    ;;
gpu)
    docker build -f docker/GPU.Dockerfile -t inference-arena-gpu:v2 "$tmp"
    ;;
*) exit 2 ;;
esac
