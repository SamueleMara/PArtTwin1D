#!/usr/bin/env bash
# Common evaluation of every run under RUNS_ROOT (default runs/red_fridge) on the predeclared distributions.
# TASK_CONFIG must be the task the runs were trained with (two cameras: RUNS_ROOT=runs/red_fridge_two_cams
# TASK_CONFIG=configs/rl/red_fridge_task_two_cams.yaml).
set -euo pipefail
cd "$(dirname "$0")/../.."
for ck in best last; do
  python -m parttwin1d.rl.evaluate --runs-root "${RUNS_ROOT:-runs/red_fridge}" \
    --task-config "${TASK_CONFIG:-configs/rl/red_fridge_task.yaml}" --config configs/rl/evaluation.yaml \
    --checkpoint "$ck" "$@"
done
