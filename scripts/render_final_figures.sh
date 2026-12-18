#!/usr/bin/env bash
# Renders the figures of the final runs of exp4_final.json, for both wave orders.
#
#   scripts/render_final_figures.sh [build_dir]
#
# Output: results/final_3012/ and results/final_0123/ (not versioned). The settings are written
# here by hand: update them if the study is rerun with other best settings.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
build="${1:-$root/build}"
binary="$build/figures/flatmobius_figures"
[ -x "$binary" ] || { echo "missing $binary (build the target flatmobius_figures)" >&2; exit 1; }

# Lower threshold, so that the last wave is shown on its own zoom.
common=(--width 0.1 --radius 0.1 --first-frequency 800.5 --ratio 500 --last-ripples 5)

render() { # order margin
  local dir="$root/results/final_$1"
  "$binary" "$dir" --only initial "${common[@]}" --order "$1" --margin "$2"
  "$binary" "$dir" --only stage "${common[@]}" --order "$1" --margin "$2"
}

render 3012 0.015
render 0123 0.02
