#!/usr/bin/env bash
# Gaussians inside ManiSkill's SAPIEN viewer (desktop window).
# Usage: bash scripts/run_maniskill_gui.sh [config] [extra args]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ "${CONDA_DEFAULT_ENV:-}" == "parttwin_sim" && -n "${PARTTWIN_ENV_HOOK:-}" ]] || {
    echo "Run inside the env: conda activate parttwin_sim  (hooks missing? bash scripts/install_conda_hooks.sh)" >&2; exit 1; }
CONFIG="${1:-configs/examples/hinged_box.yaml}"
shift || true
exec python -m parttwin1d.cli.maniskill_gui --config "$CONFIG" "$@"
