#!/usr/bin/env bash
# Regenerates the figures, the tables and the numbers of Section 6 of the paper.
#
#   scripts/reproduce_paper.sh [--no-build] [--figures-only]
#
#   --no-build      reuse the existing build/ directory
#   --figures-only  skip the GPU experiments (Tables 2 to 5): no CUDA needed
#
# Output, in results/paper/:
#   figures/figure_03_defect_eigenvalues.svg   Figure 3
#   figures/figure_05_phases.svg               Figure 5
#   figures/figure_06_psi{0..3}.png            Figure 6
#   figures/figure_07_full_strip.png           Figure 7
#   figures/figure_08_zoom_{1..8}.png          Figure 8
#   figures/stage_zooms.json                   zoom levels, figure names and wave status
#   tables/table_{2,3,4,5}.{md,tex}            Tables 2 to 5
#   tables/quoted_numbers.md                   numbers quoted in Section 6
#
# Figures 1, 2 and 4 are illustrations or third-party images and are not produced here.
# Tables and quoted numbers are compared with the values printed in the paper.
# The GPU is chosen with CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build"
OUT="$ROOT/results/paper"
RAW="$ROOT/results/figures"
EXPERIMENTS="$ROOT/results/experiments"

build=1
experiments=1
for argument in "$@"; do
  case "$argument" in
    --no-build) build=0 ;;
    --figures-only) experiments=0 ;;
    -h | --help) sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $argument" >&2; exit 2 ;;
  esac
done

# 1. Build (CUDA only when needed and available).
if [[ $build -eq 1 ]]; then
  flags=()
  if [[ $experiments -eq 1 ]]; then flags+=(-DFLATMOBIUS_BUILD_CUDA=ON); fi
  echo "== build"
  cmake -S "$ROOT/code" -B "$BUILD" ${flags[@]+"${flags[@]}"} ${CMAKE_ARGS:-}
  cmake --build "$BUILD" -j
fi
FIGURES="$BUILD/figures/flatmobius_figures"
[[ -x "$FIGURES" ]] || { echo "error: $FIGURES not found (needs Eigen and zlib)" >&2; exit 1; }

mkdir -p "$OUT/figures" "$OUT/tables"

# 2. Figures 6, 7, 8: software renderer (CPU only, a few minutes at most).
echo "== figures 6, 7, 8"
"$FIGURES" "$RAW" --only phases
"$FIGURES" "$RAW" --only stage
for j in 0 1 2 3; do cp "$RAW/psi$j.png" "$OUT/figures/figure_06_psi$j.png"; done
cp "$RAW/stage.png" "$OUT/figures/figure_07_full_strip.png"
for k in 1 2 3 4 5 6 7 8; do cp "$RAW/stage_zoom_0$k.png" "$OUT/figures/figure_08_zoom_$k.png"; done
cp "$RAW/stage_zooms.json" "$OUT/figures/stage_zooms.json"

# 3. Figures 3 and 5: analytic, standard-library Python.
echo "== figures 3 and 5"
python3 "$ROOT/scripts/paper_figures.py" "$OUT/figures"

# 4. Tables 2 to 5: GPU experiments, then formatting.
if [[ $experiments -eq 1 ]]; then
  echo "== experiments (Tables 2 to 5)"
  "$ROOT/scripts/run_experiments.sh" "$BUILD" "$EXPERIMENTS"
  echo "== verification (Section 6)"
  "$BUILD/cu/test_stage_jet" | tee "$EXPERIMENTS/verification.txt"
  echo "== tables"
  python3 "$ROOT/scripts/paper_tables.py" "$EXPERIMENTS" "$OUT/tables"
else
  echo "== tables skipped (--figures-only)"
fi

echo
echo "Figures: $OUT/figures"
[[ $experiments -eq 1 ]] && echo "Tables:  $OUT/tables"
exit 0
