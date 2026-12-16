#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "${1:-full}" in
    full|--math) ;;
    *) echo "Usage: scripts/prepare-lachesis.sh [--math]" >&2; exit 2 ;;
esac
project=${ARENA_LACHESIS:-"$PWD/runs/lachesis/Lachesis"}
repo=$(dirname "$project")
pin=$(PYTHONPATH=src python3 -c 'from inference_arena.verification.checker import REVISION; print(REVISION)')
command -v lake >/dev/null || { echo "Install Lean's elan toolchain manager first." >&2; exit 1; }
if [ ! -e "$repo" ]; then
    git clone --no-checkout https://github.com/builtin-pb/lachesis.git "$repo"
    git -C "$repo" checkout --detach "$pin"
fi
ARENA_LACHESIS="$project" PYTHONPATH=src python3 -c 'from inference_arena.verification.checker import project; print(project())'
builder="$PWD/scripts/build-lachesis.py"
cd "$project"
export LEAN_NUM_THREADS=${LEAN_NUM_THREADS:-3}
lake exe cache get Mathlib.Tactic.FieldSimp Mathlib.Tactic.Ring Mathlib.Algebra.Field.Rat
if [ "${1:-full}" = "--math" ]; then exit 0; fi
lake exe cache get $(find Model Front Proofs/Kit Tools Tests/Decided.lean Tests/Racer.lean .lake/packages/floatlib/FloatLib -name '*.lean' -exec awk '/^(public |private |meta )*import Mathlib/ {for(i=1;i<=NF;i++) if ($i ~ /^Mathlib(\.|$)/) print $i}' {} + | sort -u)
lake build +FloatLib.Floats.Formats.BinaryInterchange.Model.Fields.Proof:olean +FloatLib.Floats.Formats.BinaryInterchange.Model.Carrier:olean +FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog:olean
lake env python3 "$builder" "$pin"
