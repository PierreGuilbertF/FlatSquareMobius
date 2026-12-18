#!/usr/bin/env bash
# Reruns the numerical experiments of Section 6 of the paper (about 7 minutes on one GPU).
#
#   scripts/run_experiments.sh [BUILD_DIR] [OUTPUT_DIR] [--quick]
#
# BUILD_DIR   build tree configured with -DFLATMOBIUS_BUILD_CUDA=ON (default: build)
# OUTPUT_DIR  where the results are written (default: results/experiments)
# --quick     reduced run for a smoke test; the values then differ from the paper
#
# Outputs, one JSON file per question (see experiments/experiments_study.md):
#   exp1_geometry.json   why R = L = 0.1
#   exp2_order.json      the 24 orders of the corrugations           (Table 2)
#   exp3_sweep.json      first frequency, ratio and margin           (Tables 3 and 4)
#   exp4_final.json      final runs on 2^24 points, curve lengths    (Table 5, Section 6.4)
#
# The GPU is chosen with CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
positional=()
quick=()
for argument in "$@"; do
  case "$argument" in
    --quick) quick=(--quick) ;;
    -h | --help) sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) positional+=("$argument") ;;
  esac
done
BUILD="${positional[0]:-$ROOT/build}"
OUT="${positional[1]:-$ROOT/results/experiments}"
EXPERIMENTS="$BUILD/cu/flatmobius_experiments"

if [[ ! -x "$EXPERIMENTS" ]]; then
  echo "error: $EXPERIMENTS not found. Build it first:" >&2
  echo "  cmake -S code -B build -DFLATMOBIUS_BUILD_CUDA=ON && cmake --build build -j" >&2
  exit 1
fi
mkdir -p "$OUT"

"$EXPERIMENTS" --out "$OUT" ${quick[@]+"${quick[@]}"}
echo "Results written to $OUT"
