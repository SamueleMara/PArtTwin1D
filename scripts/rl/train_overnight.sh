#!/usr/bin/env bash
# Overnight comparison: physics_informed (narrow DR around the identified J, c) vs broad_dr (wide generic DR),
# same seed / num_envs / budget. The two methods are trained in alternating stages (--resume with a growing
# budget), so if the night is cut short both have the same number of transitions. Then the common evaluation.
#
#   PARTTWIN_FRIDGE_ASSET=$PWD/assets/real_objects/final_red_fridge_episode_000000/v000 \
#     bash scripts/rl/train_overnight.sh
#
# Env vars: SEED (1), TIMESTEPS per method (3000000), STAGE (1000000), NUM_ENVS (ppo_rgb.yaml), OUT_ROOT (runs),
# EVAL (1). Rerunning continues the existing runs under OUT_ROOT/red_fridge (use a new OUT_ROOT for a fresh start).
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${PARTTWIN_FRIDGE_ASSET:?set PARTTWIN_FRIDGE_ASSET to the identified asset folder}"
SEED=${SEED:-1}
TIMESTEPS=${TIMESTEPS:-3000000}
STAGE=${STAGE:-1000000}
OUT_ROOT=${OUT_ROOT:-runs}
METHODS="physics_informed broad_dr"

target=0
while (( target < TIMESTEPS )); do
  target=$(( target + STAGE < TIMESTEPS ? target + STAGE : TIMESTEPS ))
  for method in $METHODS; do
    echo "=== $(date '+%F %T') ${method} seed ${SEED} -> ${target} transitions"
    python -m parttwin1d.rl.train --task-config configs/rl/red_fridge_task.yaml --ppo-config configs/rl/ppo_rgb.yaml \
      --dr-config "configs/rl/${method}.yaml" --asset-root "$PARTTWIN_FRIDGE_ASSET" --seed "$SEED" \
      --out-root "$OUT_ROOT" --total-timesteps "$target" --resume ${NUM_ENVS:+--num-envs $NUM_ENVS}
  done
done

if [[ "${EVAL:-1}" == 1 ]]; then
  echo "=== $(date '+%F %T') evaluation"
  RUNS_ROOT="$OUT_ROOT/red_fridge" bash scripts/rl/evaluate_all.sh
fi
echo "=== $(date '+%F %T') done -> $OUT_ROOT/red_fridge"
