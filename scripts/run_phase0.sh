#!/usr/bin/env bash
# Phase 0 on an Apple Silicon Mac: dump two probes, print the AGX bytes,
# prove a size-preserving reload still hits the archive, then time the suite.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "scripts/run_phase0.sh needs macOS and Xcode. The parser tests run anywhere:"
  echo "  python3 -m unittest discover -s tests -v"
  exit 1
fi

if ! command -v swift >/dev/null 2>&1; then
  echo "swift not found. Install Xcode 27.2 and run xcode-select --install."
  exit 1
fi

swift build -c release --product agx-bench
BIN="$(swift build -c release --product agx-bench --show-bin-path)/agx-bench"
OUT="$ROOT/build/phase0"
mkdir -p "$OUT"

ELEMENTS=$((1 << 22))

"$BIN" dump-archive --kernel probe_noop --out "$OUT/probe_noop.metallib"
"$BIN" dump-archive --kernel probe_add_const --out "$OUT/probe_add_const.metallib"

python3 "$ROOT/tools/agx_archive.py" inspect "$OUT/probe_noop.metallib"
python3 "$ROOT/tools/agx_archive.py" extract "$OUT/probe_noop.metallib" \
  -o "$OUT/probe_noop.agx" --hexdump
python3 "$ROOT/tools/agx_archive.py" extract "$OUT/probe_add_const.metallib" \
  -o "$OUT/probe_add_const.agx" --hexdump
python3 "$ROOT/tools/agx_archive.py" diff \
  "$OUT/probe_noop.metallib" "$OUT/probe_add_const.metallib"

# Control: write the extracted bytes back. Load commands stay put.
# The run below passes failOnBinaryArchiveMiss, so a green verify means
# Metal executed this archive instead of compiling a new one.
python3 "$ROOT/tools/agx_archive.py" patch "$OUT/probe_add_const.metallib" \
  --code "$OUT/probe_add_const.agx" \
  -o "$OUT/probe_add_const.roundtrip.metallib"

"$BIN" run --kernel probe_add_const \
  --archive "$OUT/probe_add_const.roundtrip.metallib" \
  --elements 4096 --warmup 3 --iters 10 --verify

"$BIN" bench-all \
  --elements "$ELEMENTS" --rows 4096 --cols 4096 \
  --warmup 5 --iters 20 \
  --json "$OUT/bench.json"

python3 "$ROOT/benchmarks/mlx_baseline.py" \
  --elements "$ELEMENTS" --rows 4096 --cols 4096 \
  --warmup 5 --iters 20

echo
echo "Phase 0 artifacts are in $OUT"
echo "Paste the diff and the bench table into docs/LEARNING_JOURNAL.md as Entry 01."
