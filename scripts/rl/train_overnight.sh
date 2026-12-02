#!/usr/bin/env bash
# Overnight comparison: physics_informed (narrow DR around the identified J, c) vs broad_dr (wide generic DR),
# same seed / num_envs / budget / cameras. The two methods are trained in alternating stages (--resume with a
# growing budget), so if the night is cut short both have the same number of transitions. A crashed stage
# (e.g. a PhysX GPU error) is resumed from checkpoints/last.pt up to MAX_RETRIES times. Then the evaluation.
#
#   PARTTWIN_FRIDGE_ASSET=$PWD/assets/real_objects/final_red_fridge_episode_000000/v000 \
#     bash scripts/rl/train_overnight.sh
#
# Env vars: TWO_CAMS (0; 1 = cam_001 + cam_002, configs/rl/red_fridge_task_two_cams.yaml, runs in
# OUT_ROOT/red_fridge_two_cams), SEED (1), TIMESTEPS per method (3000000), STAGE (1000000), NUM_ENVS
# (ppo_rgb.yaml), OUT_ROOT (runs), MAX_RETRIES per stage (3), EVAL (1). Rerunning continues the existing runs.
set -uo pipefail
cd "$(dirname "$0")/../.."
: "${PARTTWIN_FRIDGE_ASSET:?set PARTTWIN_FRIDGE_ASSET to the identified asset folder}"
SEED=${SEED:-1}
TIMESTEPS=${TIMESTEPS:-3000000}
STAGE=${STAGE:-1000000}
OUT_ROOT=${OUT_ROOT:-runs}
MAX_RETRIES=${MAX_RETRIES:-3}
if [[ "${TWO_CAMS:-0}" == 1 ]]; then
  TASK_CONFIG=configs/rl/red_fridge_task_two_cams.yaml; RUNS="$OUT_ROOT/red_fridge_two_cams"
else
  TASK_CONFIG=configs/rl/red_fridge_task.yaml; RUNS="$OUT_ROOT/red_fridge"
fi
METHODS="physics_informed broad_dr"

train_stage() {  # method target
  local attempt=0
  while true; do
    python -m parttwin1d.rl.train --task-config "$TASK_CONFIG" --ppo-config configs/rl/ppo_rgb.yaml \
      --dr-config "configs/rl/$1.yaml" --asset-root "$PARTTWIN_FRIDGE_ASSET" --seed "$SEED" \
      --out-root "$OUT_ROOT" --total-timesteps "$2" --resume ${NUM_ENVS:+--num-envs $NUM_ENVS} && return 0
    attempt=$((attempt + 1))
    if (( attempt > MAX_RETRIES )); then
      echo "=== $(date '+%F %T') $1: stage to $2 failed $attempt times, giving up"; return 1
    fi
    echo "=== $(date '+%F %T') $1: crashed (attempt $attempt/$MAX_RETRIES), resuming from checkpoints/last.pt"
    sleep 10
  done
}

target=0
while (( target < TIMESTEPS )); do
  target=$(( target + STAGE < TIMESTEPS ? target + STAGE : TIMESTEPS ))
  for method in $METHODS; do
    echo "=== $(date '+%F %T') ${method} seed ${SEED} -> ${target} transitions ($TASK_CONFIG)"
    train_stage "$method" "$target" || exit 1
  done
done

if [[ "${EVAL:-1}" == 1 ]]; then
  echo "=== $(date '+%F %T') evaluation"
  RUNS_ROOT="$RUNS" TASK_CONFIG="$TASK_CONFIG" bash scripts/rl/evaluate_all.sh || exit 1
fi
echo "=== $(date '+%F %T') done -> $RUNS"
