#!/usr/bin/env bash
# Throughput / memory per num_envs (one subprocess each, stops at the first OOM) -> runs/benchmark/benchmark.md
set -euo pipefail
cd "$(dirname "$0")/../.."
python -m parttwin1d.rl.benchmark --task-config configs/rl/red_fridge_task.yaml --num-envs ${NUM_ENVS_LIST:-1 4 16 32 64 128 256}
