#!/usr/bin/env bash
# physics_informed: TASK_CONFIG (default configs/rl/red_fridge_task.yaml; _two_cams.yaml for cam_001 + cam_002), SEEDS (default 1..5), NUM_ENVS (default from configs/rl/ppo_rgb.yaml), TIMESTEPS (default: initial budget).
#   PARTTWIN_FRIDGE_ASSET=... SEEDS="1 2 3 4 5" TIMESTEPS=20000000 bash scripts/rl/train_ours.sh [--smoke] [--resume]
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${PARTTWIN_FRIDGE_ASSET:?set PARTTWIN_FRIDGE_ASSET to the identified asset folder}"
for seed in ${SEEDS:-1 2 3 4 5}; do
  python -m parttwin1d.rl.train --task-config "${TASK_CONFIG:-configs/rl/red_fridge_task.yaml}" --ppo-config configs/rl/ppo_rgb.yaml \
    --dr-config configs/rl/physics_informed.yaml --asset-root "$PARTTWIN_FRIDGE_ASSET" --seed "$seed" \
    ${NUM_ENVS:+--num-envs $NUM_ENVS} ${TIMESTEPS:+--total-timesteps $TIMESTEPS} "$@"
done
