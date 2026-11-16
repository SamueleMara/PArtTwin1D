# parttwin1d conda activation hook — installed as
#   $CONDA_PREFIX/etc/conda/activate.d/~~parttwin1d_activate.sh
# by scripts/install_conda_hooks.sh. Runs on `conda activate parttwin_sim`, after
# conda's own gcc/gxx/cuda-nvcc hooks (`~~` sorts last). Previous values are
# saved and restored by the matching deactivate hook. POSIX sh (bash/zsh).

# CUDA toolkit = this env's conda CUDA 12.8 (not e.g. /usr/local/cuda-* from ~/.bashrc).
export _PARTTWIN_OLD_CUDA_HOME="${CUDA_HOME-__unset__}"
export CUDA_HOME="${CONDA_PREFIX}"
export _PARTTWIN_OLD_CUDACXX="${CUDACXX-__unset__}"
export CUDACXX="${CONDA_PREFIX}/bin/nvcc"

# conda's CUDA headers live in targets/x86_64-linux/include; PyTorch's JIT gives the
# host C++ compiler only $CUDA_HOME/include -> gsplat's .cpp fail on cuda_runtime.h.
export _PARTTWIN_OLD_CPATH="${CPATH-__unset__}"
export CPATH="${CONDA_PREFIX}/targets/x86_64-linux/include${CPATH:+:${CPATH}}"

# Compile gsplat only for this GPU (value detected at hook install time).
export _PARTTWIN_OLD_TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST-__unset__}"
export TORCH_CUDA_ARCH_LIST="@TORCH_CUDA_ARCH_LIST@"

# Python 3.12 ROS/MoveIt and unrelated project paths from PYTHONPATH break this
# Python 3.11 env. Opt out with PARTTWIN_KEEP_PYTHONPATH=1.
export _PARTTWIN_OLD_PYTHONPATH="${PYTHONPATH-__unset__}"
if [ "${PARTTWIN_KEEP_PYTHONPATH:-0}" != "1" ]; then
    unset PYTHONPATH
fi

export PARTTWIN_ENV_HOOK=1
