#!/usr/bin/env bash
# Common evaluation of every run under RUNS_ROOT (default runs/red_fridge) on the predeclared distributions.
set -euo pipefail
cd "$(dirname "$0")/../.."
for ck in best last; do
  python -m parttwin1d.rl.evaluate --runs-root "${RUNS_ROOT:-runs/red_fridge}" --config configs/rl/evaluation.yaml --checkpoint "$ck" "$@"
done
