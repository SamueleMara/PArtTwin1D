#!/usr/bin/env bash
# Provenance + compatibility report (exit 1 on any incompatibility).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ "${CONDA_DEFAULT_ENV:-}" == "parttwin_sim" && -n "${PARTTWIN_ENV_HOOK:-}" ]] || {
    echo "Run inside the env: conda activate parttwin_sim  (hooks missing? bash scripts/install_conda_hooks.sh)" >&2; exit 1; }
mkdir -p outputs/logs
python -m parttwin1d.cli.doctor --provenance --check-gsplat --json outputs/logs/doctor.json "$@"
