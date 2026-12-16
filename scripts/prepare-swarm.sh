#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export ARENA_INPUTS="$PWD/runs/inputs"
python -m inference_arena.frontier.cli fetch
