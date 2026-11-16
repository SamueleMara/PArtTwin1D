#!/usr/bin/env bash
# Install the parttwin1d activate/deactivate hooks into the ACTIVE conda env
# (idempotent). Afterwards: conda deactivate && conda activate parttwin_sim
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-}" == "base" ]]; then
    echo "Activate the target env first: conda activate parttwin_sim" >&2
    exit 1
fi
arch=""
if command -v nvidia-smi >/dev/null 2>&1; then
    arch="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
fi
if [[ -z "$arch" ]]; then
    arch="$(python -c 'import torch; c=torch.cuda.get_device_capability(0); print(f"{c[0]}.{c[1]}")')"
fi
act="$CONDA_PREFIX/etc/conda/activate.d/~~parttwin1d_activate.sh"
deact="$CONDA_PREFIX/etc/conda/deactivate.d/~~parttwin1d_deactivate.sh"
mkdir -p "$(dirname "$act")" "$(dirname "$deact")"
sed "s/@TORCH_CUDA_ARCH_LIST@/${arch}/" env/conda/activate.sh > "$act"
cp env/conda/deactivate.sh "$deact"
echo "installed: $act (TORCH_CUDA_ARCH_LIST=$arch)"
echo "installed: $deact"
echo "now run:   conda deactivate && conda activate ${CONDA_DEFAULT_ENV}"
