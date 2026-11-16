#!/usr/bin/env bash
# REAL integration tests on this workstation: ManiSkill/SAPIEN PhysX (CPU+GPU),
# gsplat CUDA rasterization, and the browser GUI (system Chrome via Playwright).
# Logs: outputs/logs/test_*.log ; evidence: outputs/test_artifacts/
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ "${CONDA_DEFAULT_ENV:-}" == "parttwin_sim" && -n "${PARTTWIN_ENV_HOOK:-}" ]] || {
    echo "Run inside the env: conda activate parttwin_sim  (hooks missing? bash scripts/install_conda_hooks.sh)" >&2; exit 1; }
mkdir -p outputs/logs
rc=0
PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/integration "$@" 2>&1 | tee outputs/logs/test_integration.log
rc=$(( rc | ${PIPESTATUS[0]} ))
PARTTWIN_RUN_GUI_TESTS=1 python -m pytest -v tests/gui "$@" 2>&1 | tee outputs/logs/test_gui.log
rc=$(( rc | ${PIPESTATUS[0]} ))
exit $rc
