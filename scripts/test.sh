#!/usr/bin/env bash
# CPU unit tests + collection of every production test (GPU/GUI tests SKIP unless opted in).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[[ "${CONDA_DEFAULT_ENV:-}" == "parttwin_sim" && -n "${PARTTWIN_ENV_HOOK:-}" ]] || {
    echo "Run inside the env: conda activate parttwin_sim  (hooks missing? bash scripts/install_conda_hooks.sh)" >&2; exit 1; }
python -m pytest -q "$@"
