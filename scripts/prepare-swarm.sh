#!/bin/sh
# Reuse the pinned Linux build across Agent Swarm releases on the same host.
set -eu
cache="${XDG_CACHE_HOME:-$HOME/.cache}/inference-arena"
mkdir -p "$cache" runs
pin=$(sed -n 's/^pin=//p' scripts/build-blis.sh)
test -n "$pin"
binary="$cache/blis-$pin"
if [ ! -x "$binary" ]; then
    command -v go >/dev/null || {
        echo "Install Go on the server to build BLIS, or place the pinned executable at $binary." >&2
        exit 1
    }
    sh scripts/build-blis.sh "$binary"
fi
install -m 755 "$binary" runs/blis
