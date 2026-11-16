# Installation

Target: the **existing** `parttwin_sim` Conda env (Python 3.11.18, torch
2.11.0+cu128, SAPIEN 3.0.3, CUDA 12.8 toolkit from conda). Nothing here
recreates the env or reinstalls torch/CUDA.

## Fresh clone (other machine)

```bash
git clone --recurse-submodules git@github.com:SamueleMara/PArtTwin1D.git
cd PArtTwin1D
conda activate parttwin_sim          # or an env with the same torch/SAPIEN/CUDA versions
bash scripts/bootstrap_submodules.sh
```

## Existing checkout (`~/PArtTwin1D`)

```bash
conda activate parttwin_sim
cd ~/PArtTwin1D
bash scripts/bootstrap_submodules.sh   # = git submodule update --init --recursive
                                       #   + pip install --no-deps -e third_party/{ManiSkill,nerfview}
                                       #   + BUILD_NO_CUDA=1 pip install --no-deps -e third_party/gsplat
                                       #   + pip install --no-deps -e .
                                       #   + viser/splines pins, pip check, doctor
```

Everything the build/runtime needs is **confined to the conda env**: just
`conda activate parttwin_sim`. `bootstrap_submodules.sh` (or
`bash scripts/install_conda_hooks.sh` alone) installs two conda hooks from
`env/conda/` into the env:

* `$CONDA_PREFIX/etc/conda/activate.d/~~parttwin1d_activate.sh` (runs after conda's
  own gcc/gxx/cuda-nvcc hooks, which already set `CC`/`CXX` to the conda GCC 14):
  * `CUDA_HOME=$CONDA_PREFIX`, `CUDACXX=$CONDA_PREFIX/bin/nvcc` — otherwise a
    `CUDA_HOME` from `~/.bashrc` (here `/usr/local/cuda-11.8`) leaks in and gsplat
    would JIT against the wrong toolkit;
  * `CPATH=$CONDA_PREFIX/targets/x86_64-linux/include` — conda's CUDA headers; the
    host compiler of gsplat's `.cpp` bindings needs `cuda_runtime.h`;
  * `TORCH_CUDA_ARCH_LIST` = this GPU (detected at install time, `8.9` here);
  * `unset PYTHONPATH` — ROS Jazzy / MoveIt Python 3.12 paths break this Python 3.11
    env (opt out: `PARTTWIN_KEEP_PYTHONPATH=1`).
* `deactivate.d/~~parttwin1d_deactivate.sh` restores every previous value on
  `conda deactivate` (verified byte-identical round trip).

The gsplat extension stays cached in `~/.cache/torch_extensions/py311_cu128/gsplat_cuda/`
(`TORCH_EXTENSIONS_DIR` is not changed). `parttwin doctor` reports a missing or
inactive hook as a problem with the fix.

### First gsplat use

The first `import gsplat.cuda._backend` after a source-path change JIT-compiles
the extension (measured: 252 s with `MAX_JOBS=8`; gsplat defaults to 10 jobs; warm import afterwards
2.5 s). This is compilation, not a hang — `VERBOSE=1` shows ninja progress.
Changing the compiler, source paths or flags forces a rebuild; environment
variables like `CPATH`/`MAX_JOBS` do not.

## Verify

```bash
python -m parttwin1d.cli.doctor --provenance --check-gsplat   # verdict: COMPATIBLE, runtime mode: source
python -m pytest -q                                           # unit tests; GPU/GUI tests SKIPPED unless opted in
```

## Remote use (SSH)

The GUI binds `127.0.0.1` by default. From your laptop:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@workstation
# then open http://127.0.0.1:8080 locally
```

If the port is busy viser binds the next free one; the CLI prints a warning and
the actual URL.
