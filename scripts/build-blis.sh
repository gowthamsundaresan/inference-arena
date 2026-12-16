#!/bin/sh
# Build from a verified upstream revision. The operating system supplies Git and Go.
set -eu
dest="${1:-runs/blis}"
pin=93da4b49d15c542ff60cadecf950b0f4f56d1aa2
mkdir -p "$(dirname "$dest")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git clone --quiet --single-branch --branch v0.26.0 --depth 1 https://github.com/inference-sim/inference-sim.git "$tmp/src"
test "$(git -C "$tmp/src" rev-parse HEAD)" = "$pin"
(cd "$tmp/src" && CGO_ENABLED=0 go build -mod=readonly -trimpath -o "$tmp/blis" .)
if [ "$(go env GOOS)" = "$(go env GOHOSTOS)" ] && [ "$(go env GOARCH)" = "$(go env GOHOSTARCH)" ]; then
    "$tmp/blis" version --json
fi
install -m 755 "$tmp/blis" "$dest"
