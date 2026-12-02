#!/usr/bin/env bash
# Asset authority + reset manifest + scripted physical-contact closure, then the RL tests (GPU gates opt-in).
#   PARTTWIN_FRIDGE_ASSET=/path/to/final_red_fridge_episode_000000/v000 bash scripts/rl/preflight.sh [--gpu-tests]
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${PARTTWIN_FRIDGE_ASSET:?set PARTTWIN_FRIDGE_ASSET to the identified asset folder}"
python -m parttwin1d.rl.train --preflight --task-config configs/rl/red_fridge_task.yaml --asset-root "$PARTTWIN_FRIDGE_ASSET"
python -m pytest -q tests/rl
if [[ "${1:-}" == "--gpu-tests" ]]; then PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/rl; fi
