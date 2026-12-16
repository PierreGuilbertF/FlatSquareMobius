#!/usr/bin/env bash
# Reproduces the numerical experiments of one complete four-wave stage.
#
#   scripts/run_experiments.sh [BUILD_DIR] [OUTPUT_DIR]
#
# BUILD_DIR   build tree configured with -DFLATMOBIUS_BUILD_CUDA=ON (default: build)
# OUTPUT_DIR  where the results are written (default: results/experiments)
#
# Outputs (JSON = parameters, sampling, defect after each wave, every curve):
#   stage_rho1_selected.json / .txt   selected stage   (rho 1, delta 0.03)
#   stage_rho1_previous.json / .txt   previous stage   (rho 1, delta 0.04)
#   stage_rho05_gentle.json  / .txt   gentle stage     (rho 0.5, delta 0.04)
#   sampling_convergence.txt          sup ||D|| against the number of samples
#   sweep_delta_frequencies.csv       margin / frequency-ratio sweep
#
# The GPU is chosen with CUDA_VISIBLE_DEVICES, e.g. CUDA_VISIBLE_DEVICES=1.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="${1:-$ROOT/build}"
OUT="${2:-$ROOT/results/experiments}"
JET="$BUILD/cu/flatmobius_jet"
CURVES=1048576 # Monte Carlo strata per curve

if [[ ! -x "$JET" ]]; then
  echo "error: $JET not found. Build it first:" >&2
  echo "  cmake -S code -B build -DFLATMOBIUS_BUILD_CUDA=ON && cmake --build build -j" >&2
  exit 1
fi
mkdir -p "$OUT"

run_stage() { # name, then the flatmobius_jet arguments
  local name="$1"
  shift
  echo "== $name"
  "$JET" "$@" --curves "$CURVES" --json "$OUT/$name.json" | tee "$OUT/$name.txt"
}

# Table 4.1 / 4.2: the three complete stages (defaults of configuration.h = selected).
run_stage stage_rho1_selected
run_stage stage_rho1_previous --rho 1 --margin 0.04 --frequencies 200.5 4e4 8e6 1.6e9
run_stage stage_rho05_gentle --rho 0.5 --margin 0.04 --frequencies 20.5 164 1968 23616

# Convergence of the estimated suprema with the number of low-discrepancy samples.
echo "== sampling convergence"
{
  for n in 4194304 16777216 67108864; do
    echo "# samples = $n"
    "$JET" --samples "$n"
  done
} | tee "$OUT/sampling_convergence.txt"

# Table 4.3: sweep at rho = 1, frequencies N1 * r^k (k = 0..3), 4.2 M samples.
# The first wave (psi_3) needs a half-integer frequency, hence N1 = 200.5, 400.5, ...
echo "== sweep"
csv="$OUT/sweep_delta_frequencies.csv"
echo "delta,N1,ratio,sup_defect,mean_defect,min_eig_defect" >"$csv"
sweep() { # delta N1 ratio
  local delta="$1" n1="$2" ratio="$3" freqs row
  freqs="$(awk -v n="$n1" -v r="$ratio" 'BEGIN { for (k = 0; k < 4; ++k) printf "%.17g ", n * r ^ k }')"
  # shellcheck disable=SC2086
  row="$("$JET" --rho 1 --margin "$delta" --frequencies $freqs --samples 4194304 |
    awk -F'\t' '$1 == 4 { print $3 "," $4 "," $5; exit }')"
  echo "$delta,$n1,$ratio,$row" | tee -a "$csv"
}
for delta in 0.02 0.03 0.04; do
  for ratio in 200 300 400; do sweep "$delta" 200.5 "$ratio"; done
done
sweep 0.02 400.5 200
sweep 0.02 400.5 300
sweep 0.03 400.5 200
sweep 0.03 400.5 300
sweep 0.02 800.5 300
sweep 0.03 800.5 300

echo "Results written to $OUT"
