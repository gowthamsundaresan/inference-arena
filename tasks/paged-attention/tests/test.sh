#!/bin/sh
set -eu
exec python -I -m inference_arena.harbor.frontier paged-attention
