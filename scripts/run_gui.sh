#!/usr/bin/env bash
# DEFAULT GUI: ManiSkill viewer (simulation, physics, robot) with the Gaussians composited in.
# Usage: bash scripts/run_gui.sh [config] [extra args]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ "${CONDA_DEFAULT_ENV:-}" == "parttwin_sim" && -n "${PARTTWIN_ENV_HOOK:-}" ]] || {
    echo "Run inside the env: conda activate parttwin_sim  (hooks missing? bash scripts/install_conda_hooks.sh)" >&2; exit 1; }
CONFIG="${1:-configs/examples/hinged_box.yaml}"
shift || true
exec python -m parttwin1d.cli.gui --config "$CONFIG" "$@"
