# Implementation report — repository refactor, pinned submodules, ManiSkill × 3DGS, live 3D GUI

Date: 2026-11-16 · Branch: `feature/maniskill-3dgs-gui` · Workstation: RTX 4070 Laptop (SM 8.9, 8 GB),
driver 580.178.04, conda env `parttwin_sim` (Python 3.11.18, torch 2.11.0+cu128, SAPIEN 3.0.3).
All results below were observed on this machine; logs are in `outputs/logs/` (gitignored run artefacts).

---

## 1. Before (audit)

State found: only `README.md` tracked on `main`; all pre-refactor work (`parttwin1d/sim/*`, `scripts/*`,
`tests/*`, `configs/*`) untracked, plus a stray archive `e .zip`. It was committed unchanged as the
audit baseline `3f2efe1` before any move.

### 1a. Root `pytest` collection failure — `parttwin_smoke`

* `tests/test_sh_directions.py:7-9`, `tests/test_transforms.py:4,7`, `tests/test_robotless_env.py:54,92`
  imported `parttwin_smoke`, a package from the v2/v3 smoke ZIPs that no longer existed in the repo.
* The env still had the editable distribution `parttwin-maniskill-gs-smoke 0.3.0`
  (`__editable___parttwin_maniskill_gs_smoke_0_3_0_finder.py`, `MAPPING = {'parttwin_smoke':
  '/home/samuelemara/PArtTwin1D/parttwin_smoke'}` → a non-existent path; older copies sit in
  `~/.local/share/Trash/files/{parttwin_smoke,parttwin_maniskill_gs_v2,…}`), so
  `ModuleNotFoundError: No module named 'parttwin_smoke'` at collection → *"Interrupted: 2 errors during collection"*.
* With the default shell `PYTHONPATH` (ROS Jazzy / MoveIt Python 3.12 paths), collection failed even
  earlier: ROS's `launch_testing` pytest11 plugin → `ModuleNotFoundError: No module named 'lark'`.

### 1b. The "stall" after `Loaded 1480 Gaussians across 2 URDF links` — two real, distinct failures

1. **gsplat JIT build (CUDA extension), not a deadlock.** `~/.cache/torch_extensions/py311_cu128/gsplat_cuda`
   held `gsplat_cuda.so` from 12:13 but all 20 `.cu` objects re-compiled 14:18–14:23 (ninja log), because
   `scripts/activate_sim.sh` had switched `CC/CXX` to the conda GCC 14 wrappers (command line changed ⇒
   rebuild; `MAX_JOBS=2` ⇒ minutes of nvcc with no output). `ninja -n -d explain` showed 9 host `.cpp`
   objects still dirty and the link never run. Completing the build with the same environment failed
   deterministically in **4 s, rc=1**:
   `torch/include/c10/cuda/CUDAMiscFunctions.h:7: fatal error: cuda_runtime.h: No such file or directory`
   (log: `outputs/logs/gsplat_jit_build.log`). Root cause: conda CUDA 12.8 keeps headers in
   `$CONDA_PREFIX/targets/x86_64-linux/include`; nvcc finds them via `nvcc.profile`, PyTorch only gives the
   host compiler `-isystem $CUDA_HOME/include`. The `_jit_compile()` `TypeError` printed earlier is
   gsplat's caught signature probe (`gsplat/cuda/_backend.py:93-113`), not the terminal error.
   **Fix:** `scripts/activate_sim.sh` exports `CPATH=$CONDA_PREFIX/targets/x86_64-linux/include`
   (env var ⇒ no ninja command change ⇒ cached `.cu` objects reused): incremental build **94 s, rc=0**
   (`outputs/logs/gsplat_jit_build2.log`).
2. **Rasterization call assertion.** With a working extension, the original script
   (`scripts/render_articulated.py` → `parttwin1d/sim/renderer.py:103-106`, `rasterization(...,
   render_mode="RGB+ED", backgrounds=bg, packed=True)`) prints the "Loaded 1480 Gaussians" line and then
   fails: `gsplat/cuda/_wrapper.py:598 assert backgrounds.shape == image_dims + (channels,)` →
   `AssertionError: torch.Size([1, 4])`, rc=1 after 5.4 s. Reproduced from the baseline commit in an
   isolated copy: `outputs/logs/baseline_render_articulated_repro.log`. In gsplat 1.5.3,
   `rasterize_to_pixels` derives `image_dims` from packed `means2d [nnz,2]` → `()`, so any documented
   `[C,D]` background fails. **Fix:** `packed=False` (as gsplat's own `examples/simple_viewer.py`).

### 1c. Other defects found and fixed

* Old `tests/test_maniskill_no_robot.py`, `tests/test_renderer_contract.py`, `tests/test_robotless_env.py`
  mocked ManiSkill/SAPIEN/gsplat entirely (no integration evidence).
* `set_joint_drive_targets(..., joint_indices=torch.arange(...))` on GPU PhysX: dtype mismatch in
  `get_joint_target_indices` (`int64` vs `int32`) and an unbounded cache keyed by tensor identity →
  now `joints=` on both backends (ManiSkill's recommended form).
* Implicit identity `T_link_ply`/`T_world_root` were accepted silently → now required fields.

## 2. After

### 2a. Tree (created / moved)

```
.gitmodules                          third_party/{ManiSkill,gsplat,nerfview}  (submodules)
Makefile  pyproject.toml (parttwin1d 0.4.0, src layout, `parttwin` entry point, pytest config)
src/parttwin1d/
  __init__.py  _pins.py
  config/{schema,loader,validate}.py
  assets/{gaussian_ply,urdf,frame_alignment}.py        (gaussian_ply.py ← git mv parttwin1d/sim/assets.py)
  geometry/{se3,cameras}.py                             (se3.py ← git mv parttwin1d/sim/geometry.py)
  sim/{env,articulation,state}.py                       (env.py ← git mv parttwin1d/sim/env.py)
  rendering/{gaussians,link_adapter,gsplat_backend,cameras,observations}.py
                                                        (gsplat_backend.py ← git mv parttwin1d/sim/renderer.py)
  viewer/{server,render_callback,controls,overlays,coordination}.py
  evaluation/{consistency,profiling}.py
  cli/{__init__,doctor,inspect,render,gui}.py           (doctor/inspect/render ← git mv scripts/*.py)
configs/examples/hinged_box.yaml  configs/real_object.template.yaml  configs/gui.defaults.yaml
examples/hinged_box/{model.urdf,base.ply,door.ply,generate_fixture.py}  examples/demo_articulated.py
tests/{conftest.py, unit/*, integration/*, gui/*}
scripts/{activate_sim.sh,bootstrap_submodules.sh,check_environment.sh,test.sh,test_gpu.sh,run_gui.sh,capture_gui_evidence.py}
requirements/{runtime.in,gui.in,dev.in,environment.lock.md}
docs/{architecture,installation,coordinate_frames,urdf_and_gaussians,gui,testing,third_party,IMPLEMENTATION_REPORT}.md, docs/images/
assets/{README.md,.gitkeep}
legacy/experiments/{MANIFEST.md, tests/, scripts/, docs/, fixtures/, quarantine/SHA256SUMS}
```

The production namespace is only `parttwin1d`; `legacy/` is not importable and not collected.

### 2b. API boundaries

* `config.load_config(path) -> ObjectConfig` (YAML/JSON, schema v1, unknown keys rejected, paths relative to the file).
* `sim.env.create_env(cfg, backend)` → robot-free `ArticulatedTwinEnv`; `sim.articulation.ArticulationDriver`
  (`set_q_kinematic`, `set_joint_kinematic`, `step_dynamics(drive_target=|joint_force=)`, `snapshot()`);
  `sim.state.StateSnapshot` (immutable) and `link_poses_tensor(env, links) -> [B,L,4,4]` on device.
* `rendering.gsplat_backend.ArticulatedGaussianRenderer`: `from_config`, `bind_articulation`,
  `update_from_snapshot`, `render(camera) -> RenderResult`, `render_batch`, `render_observation(snapshot, cameras)`.
* `rendering.observations.export_result / load_export` (the only GPU→CPU export path).
* `viewer.server.GuiApp` (+ `viewer.coordination.SimulationCoordinator`).

### 2c. Submodules and provenance

| Submodule | URL | Pinned SHA | Version | License |
|---|---|---|---|---|
| `third_party/ManiSkill` | https://github.com/mani-skill/ManiSkill.git | `a4a4f9272ad64b1564035874b605ceb687b63ed8` | v3.0.1 | Apache-2.0 |
| `third_party/gsplat` | https://github.com/nerfstudio-project/gsplat.git | `937e29912570c372bed6747a5c9bf85fed877bae` | v1.5.3 | Apache-2.0 |
| ↳ nested `glm` | https://github.com/g-truc/glm.git | `2d4c4b4dd31fde06cfffad7915c2b3006402322f` | (gsplat pin) | MIT |
| `third_party/nerfview` | https://github.com/nerfstudio-project/nerfview.git | `4538024fe0d15fd1a0e4d760f3695fc44ca72787` | 0.1.2 (+3) — the commit gsplat v1.5.3 pins | MIT per `pyproject.toml` (no LICENSE file at this commit; upstream later added Apache-2.0) |

Runtime mode **`source`** (one mode, no mixing): `parttwin doctor --provenance --check-gsplat` →
`mani_skill … ← third_party/ManiSkill/mani_skill/__init__.py`, `gsplat … ← third_party/gsplat/gsplat/__init__.py`,
`nerfview … ← third_party/nerfview/nerfview/__init__.py`, all `pin OK`, CUDA extension
`~/.cache/torch_extensions/py311_cu128/gsplat_cuda/gsplat_cuda.so` loaded, nvcc 12.8.93, torch CUDA 12.8,
SM 8.9, **verdict: COMPATIBLE** (`outputs/logs/final_doctor.log`, `outputs/logs/doctor.json`).
Before switching, the installed wheels were diffed against the tags: gsplat byte-identical; ManiSkill
Python modules identical. The source switch cost one gsplat JIT rebuild: **252 s** (rc=0), warm import 2.5 s.
Torch, SAPIEN, NumPy and the CUDA toolkit were not reinstalled. Env delta (`pip freeze` before/after):
removed `parttwin-maniskill-gs-smoke`; wheels `gsplat`/`mani_skill` → editable submodules; added
`nerfview` (editable), `viser 1.1.1`, `splines 0.3.3`, `msgspec`, `websockets`, `zstandard`,
`playwright 1.65.2`, `greenlet`; `rich 15.0.0 → 14.3.4` (viser pin). `pip check`: clean.

## 3. Tests (all commands from `~/PArtTwin1D` inside `conda activate parttwin_sim`)

| Command | Result | Exit | Wall | Evidence |
|---|---|---|---|---|
| `python -m pytest -q` | **71 passed, 39 skipped** (opt-in tiers) | 0 | 8.6 s | `outputs/logs/final_pytest_root.log` |
| same, with ROS Jazzy + MoveIt `PYTHONPATH` exported and plugin autoload **on** | 71 passed, 39 skipped — collects cleanly | 0 | 6.8 s | session log |
| `bash scripts/bootstrap_submodules.sh` (re-run, idempotent) | editable installs, `pip check` clean, doctor COMPATIBLE | 0 | — | `outputs/logs/bootstrap_rerun.log` |
| `python -m parttwin1d.cli.doctor --provenance --check-gsplat` | COMPATIBLE, mode `source` | 0 | 4.7 s | `final_doctor.log` |
| `python -m parttwin1d.cli.inspect --config configs/examples/hinged_box.yaml` | 0 errors, 0 warnings | 0 | 0.5 s | `final_inspect.log` |
| `PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/integration` | **28 passed** | 0 | 34.2 s | `final_integration.log` |
| `python -m parttwin1d.cli.render … --frames 20 --out outputs/hinged_box` | 20 frames × 2 cameras | 0 | 10.1 s | `final_render.log`, `outputs/hinged_box/report.json` |
| `PARTTWIN_RUN_GUI_TESTS=1 python -m pytest -v tests/gui` | **12 passed** (incl. latency guard) | 0 | 50.0 s | `final_gui_tests.log`, `outputs/test_artifacts/gui_*.png` |
| `python -m parttwin1d.cli.gui --config … --port 8080` (manual) | served, Ctrl+C → "shut down cleanly" | 0 | — | `outputs/logs/gui_manual.log` |

### 3a. Unit tests (CPU) — 71 PASS

| File | # | Mocking |
|---|---|---|
| `test_se3.py` | 14 | none (inverse/compose, covariance vs quaternion composition `R(q_wp⊗q_g)=R_wp R_g`, 180° quats, reflections/scale rejected) |
| `test_cameras.py` | 6 | none (optical axes ±, `fx≠fy`, `cx≠W/2`, skew rejected, virtual K == `nerfview.CameraState.get_K`) |
| `test_ply.py` | 12 | none (degrees 0–3 round trip, channel-major `f_rest`, log-scale/logit activation, zero quaternion, point cloud rejected) |
| `test_asset_schema.py` | 21 | none (CWD-independent paths, 14 invalid-config cases, URDF bindings, collision-containment alignment ≥99 %, capture-world algebra) |
| `test_imports.py` | 5 | none (namespace, no smoke/Trash, lazy SAPIEN import, root `pytest --collect-only`) |
| `test_splat_link_pose.py` | 5 | one test patches the SH kernel to capture directions |
| `test_coordination.py` | 8 | **stand-in driver** (threading/coalescing only) |

### 3b. Physical ManiSkill/SAPIEN tests (real PhysX) — 14 PASS (7 × `physx_cpu`, 7 × `physx_cuda`)

Non-identity `T_world_root` (yaw 0.6 rad, t = (0.3, −0.2, 0.15)). Measured (`outputs/test_artifacts/physx_checks_*.json`):

| Quantity | physx_cpu | physx_cuda | bound |
|---|---|---|---|
| door rotation error vs analytic hinge (6 q values) | 2.3e-7 rad | 4.7e-7 rad | < 1e-4 |
| door translation / pivot drift | 1.1e-7 m | 2.2e-7 m | < 1e-5 |
| fixed base deviation | 0 | 0 | < 1e-6 |
| root pose error (after reset and reconfigure) | 1.4e-8 | 1.4e-8 | < 1e-5 |
| kinematic preview sim time | 0 s | 0 s | = 0 |
| PD drive to 1.2 rad, 2.0 s | q = 1.1880 | q = 1.1880 | (1.0, 1.2] |
| zero input at q = 0.5 (vertical hinge) | 0 drift | 0 drift | < 1e-3 |
| +1 N·m for 0.5 s from 0.5 rad | 0.5483 | 0.5483 | > 0.501 |

Also: `agent is None`, obs `{agent: {}, extra: {qpos, qvel}}`, `get_state_dict()` without controller,
state round trip, limit violation rejected, `link_poses_tensor` `[1,2,4,4]` on `cuda:0` (GPU PhysX) matches the snapshot.

### 3c. Real gsplat CUDA tests — 12 + 2 PASS

`test_real_kernel_no_fallback`, `test_render_changes_with_joint_and_static_link_fixed` (static base world
Gaussians bit-identical, door Gaussians move > 0.3 m, return to q0 bit-identical, canonical checksum unchanged),
`test_sh_rigid_invariance[0|1|3]` (max |ΔRGB| < 2e-3), `test_world_frame_sh_would_be_wrong` (negative control > 2e-2),
`test_canonical_sh_equals_gsplat_reference_at_identity`, `test_depth_occlusion_independent_of_link_order`
(red/blue planes, both link orders, nearer plane wins and images match to 1e-4), `test_exact_principal_point_and_focal`
(cx+12/cy−7 ⇒ exact pixel shift; fy×1.5 ⇒ vertical stretch only), `test_export_roundtrip`,
`test_gui_callback_equals_offline_render` (pre-JPEG, bit-identical), `test_profile_steady_state`,
`test_render_cli_sweep[physx_cpu|physx_cuda]` (GPU PhysX + gsplat in one process).

### 3d. GUI tests in a real browser — 12 PASS (headless system Chrome 152 via Playwright, live server)

live Gaussian RGB visible in the browser canvas (red-door pixel count) · mouse orbit, right-drag pan, wheel zoom
each produce a **new** gsplat render with a new c2w (same snapshot revision); viewport resize ⇒ new virtual K ·
slider typed 0 → 1.0 → 0 → 1.0 rad and mouse-dragged: door pose matches the analytic hinge (< 1e-4 rad), base
unchanged, readout/slider synced, overlay node follows the SAPIEN pose, no drift back at 0 · Play advances q, Pause
holds q exactly, Step advances one frame · overlay toggle hides frames while splats stay rendered · error surfaced
in the GUI ("switch to dynamics mode…") with the owner thread alive · dynamics mode via dropdown + Step ×10
advances sim time · Export writes orbit + calibrated metadata (exact K `[[600,0,331.5],[0,590,236],[0,0,1]]`, c2w, q,
T_world_link) and images · calibrated panel uses exact K · two browsers: independent cameras, shared q (slider
in client 2 updates client 1's slider and both re-render), disconnect/reconnect · CLI Ctrl+C with a connected
browser ⇒ exit 0 "shut down cleanly".

Manual (human) GUI check: **NOT RUN by a human** in this session — all GUI checks above were automated in a real
browser; a hardware-accelerated desktop browser session remains for the operator (§6).

## 4. GUI

Launch: `python -m parttwin1d.cli.gui --config configs/examples/hinged_box.yaml --host 127.0.0.1 --port 8080`
→ `http://127.0.0.1:8080` (if busy, viser binds the next port and the CLI warns; on this workstation 8080 is held by
another service, so the manual run served on 8081).

| q = 0 (RGB) | q = 1.0 rad (RGB, same camera) |
|---|---|
| ![](images/gui_rgb_q0.png) | ![](images/gui_rgb_q1.png) |
| **depth (m, colorbar)** | **link ID** |
| ![](images/gui_depth_q1.png) | ![](images/gui_linkid_q1.png) |

Offline sweep (calibrated `front_oblique`, exact K), q = 0, 0.68, 1.3 rad: ![](images/offline_sweep_front_oblique.png)

The hinge rotates the red door about the left post (+z through the base origin, opening towards +y); the gray
frame and the RGB triad (+X red, +Y green, +Z blue up — confirming the OpenCV camera convention without any
extra flip) stay fixed. Known limitations: orbit view uses a virtual K (fx = fy, centred principal point), exact
calibrated K is in the Calibrated view panel and exports; frames are JPEG for transport; the software-WebGL toast in
headless/VM browsers concerns only the browser's overlay drawing.

## 5. Measurements (synthetic hinged box, 1 915 Gaussians: base 385 + door 1 530, SH degree 3)

| Item | Value |
|---|---|
| Scene setup (ManiSkill robot-free env + reset) | 3.0 s |
| PLY load + GPU upload | 0.26 s |
| gsplat JIT compile (one-time, source paths) | 252 s; warm extension import 2.5 s |
| First rasterization in a process (CUDA lazy init) | 106 ms |
| Steady state 640×480, 1 camera | median 1.25 ms (≈800 fps), p95 1.27 ms, peak GPU mem 26.9 MB |
| Steady state 640×480 + link-ID channels | median 1.46 ms (≈685 fps), peak 33.8 MB |
| Steady state 1280×960 | median 1.91 ms (≈523 fps), peak 62.0 MB |
| GUI frame (960×776 incl. device→host copy, colouring) | 3–7 ms per render; delivered via JPEG websocket |
| GUI orbit latency, camera update → frame sent (real Chrome drag) | **11.6 ms median / 15.4 ms p90 at 960×853** (follow-up fix; was 53.5 / 73.5 ms at ≈700×630 — CPU post-processing ×2 and a ≈10 ms depth-PNG encode on every motion frame) |
| Per-link alignment (Gaussian means inside URDF collision primitives) | base 100.0 %, door 100.0 % |
| Kinematic pose error (see §3b) | ≤ 4.7e-7 rad, ≤ 2.2e-7 m |

Scene type: synthetic tracked fixture (`examples/hinged_box`), not a reconstruction.

## 6. Incomplete / outstanding

* **Real object asset (implementation step 7): NOT RUN — no input.** No URDF + per-link Graphdeco PLY export was
  found locally (searched `~` to depth 6; only raw captures/COLMAP data, e.g. `~/real_poses_before_20261112/…`,
  `~/Joint3DGS/ArtRigGS/output/…`, and no URDFs). No calibration was invented. Reproduce once an export exists:
  copy `configs/real_object.template.yaml`, fill measured values, then
  `python -m parttwin1d.cli.inspect --config <file>` and `python -m parttwin1d.cli.gui --config <file>`.
* Human check in a hardware-accelerated desktop browser (and over SSH forwarding) not performed in this session.
* `debug-physx` SAPIEN mesh viewer mode not implemented (optional in the spec).
* Video recording from the GUI not implemented (optional/later).
* Mesh collision shapes are not drawn as overlays and are skipped by the alignment check (primitives only).
* Multi-environment batching and PPO-scale throughput: interface only (`render_observation`, `link_poses_tensor`),
  not implemented or benchmarked.
* nerfview's license at the pinned commit (MIT in `pyproject.toml`, no LICENSE file; later upstream Apache-2.0)
  and plyfile's GPL-3.0+ should be reviewed before redistribution.
* Port 8080 is occupied on this workstation by a process not visible to this user; the GUI falls back to the next port.

## 7. Operator commands

```bash
conda activate parttwin_sim && cd ~/PArtTwin1D && bash scripts/bootstrap_submodules.sh
conda deactivate && conda activate parttwin_sim   # once, after bootstrap installed the conda hooks
python -m parttwin1d.cli.gui --config configs/examples/hinged_box.yaml --port 8080
```

---

## Addendum — Gaussians inside ManiSkill's own viewer (`parttwin maniskill-gui`)

* **Wiring:** ManiSkill's viewer (`sapien_utils.create_viewer(env._viewer_camera_config)` +
  `env._setup_viewer()`, i.e. exactly `render_human()`), with a generated SAPIEN shader pack
  (installed SAPIEN 3.0.3 `default` + patched `composite0.frag`) and a SAPIEN viewer plugin that
  renders gsplat from the window camera every frame and uploads premultiplied RGBA + depth
  textures; the composite pass depth-tests them against the SAPIEN gbuffer. Zero frame lag:
  same camera, same frame.
* **Verified before building:** custom samplers bind by name via `set_camera_texture`; texture
  row 0 = top; depth occlusion correct both ways; window camera → OpenCV K/c2w matches a
  rasterized SAPIEN marker to < 0.5 px. `RenderWindow.set_intrinsic_parameters` gave an
  inconsistent projection (P00 = 885 for fx = 600 @ 640 px) → not used; calibrated presets use
  pose + vertical FOV.
* **Bugs found on the way:** `render_human()` draws before plugins can bind textures (split
  creation); SAPIEN `select_entity` overrides visibility of the selected link (proxies re-shown
  and occluding splats) → visibility enforced per frame; TransformWindow UI is lazy → selection
  deferred to after the first frame.
* **Tests** (`tests/gui/test_maniskill_viewer.py`, real window, PhysX, gsplat — 7 PASS):
  ManiSkill viewer + shader pack in use; splats visible in the composited frame; zero-lag
  camera invariant over 3 camera changes; gsplat depth vs SAPIEN-rasterized door proxy
  median 8.5 mm / p90 9.8 mm over 55 814 px (proxy face 10 mm in front of splats); proxies
  occlude / un-occlude; joint motion through our API and through SAPIEN's articulation API
  both move the splats in the same frame; physics + sweep; orbit **35 fps** at 960×720 with
  per-frame re-render; export. Unit: shader patch + camera math (3 PASS).
* **Classical nerfstudio viewer: not integrated** — `pip install nerfstudio` (1.1.5) dry run
  would downgrade gsplat 1.5.3→1.4.0, numpy 2.4.6→1.26.4, viser 1.1.1→0.2.7.

![](images/maniskill_viewer_q0_q1.2.png)

### Addendum 2 — ManiSkill viewer stability/interactivity (user report: "not stable, not interactive")

Root causes found with injected X11 input (XTest) and window inspection (`xwininfo`):
1. **Two windows**: with `render_mode="human"` ManiSkill's `_reconfigure` already creates the
   viewer; a second one was created → one never-polled window froze ("not responding") and could
   take the input. Fix: reuse `env._viewer`. Test: exactly one SAPIEN window.
2. **Camera teleport on first drag**: `viewer.set_camera_pose()` without updating SAPIEN's
   ControlWindow controllers → the next drag applied a stale controller pose (1.4 m jump, object
   lost). Fix: orbit (arc) mode focused on the twin, all camera changes through the controllers,
   object-scaled wheel step.
3. **Panel over the viewport / off-screen**: ImGui restored a saved position from another window
   size. Fix: panel ID keyed by window size, default top-right. Layout fixed (one status line).
Real-input test (opt-in, moves the pointer): orbit keeps the object in view, zoom 1.70→1.24 m in
3 notches, panel slider click q→1.088 rad, pan 0.16 m; 71–73 fps at 960×720–1600×1000.
Browser GUI (`parttwin gui`, viser + nerfview) unchanged and still passing (12/12).

### Addendum 3 — environment settings confined to the conda env

`scripts/activate_sim.sh` was removed. Its settings are now conda `activate.d`/`deactivate.d`
hooks (`env/conda/`, installed by `scripts/install_conda_hooks.sh`, called from bootstrap), so
`conda activate parttwin_sim` alone is sufficient. Plain activation was found to inherit
`CUDA_HOME=/usr/local/cuda-11.8` from `~/.bashrc` (wrong toolkit for torch cu128) and the ROS
`PYTHONPATH`; the hook fixes both and `conda deactivate` restores the previous values
(byte-identical round trip verified). Dropped as unnecessary: `PYTEST_DISABLE_PLUGIN_AUTOLOAD`
(ROS plugins blocked in `pyproject.toml`), `MAX_JOBS`, `CC`/`CXX` (set by conda's gxx hook).
Sections 1b/2a above describe the historical script.

### Addendum 4 — free-orbit controls and overlay placement (user report)

* ManiSkill window: SAPIEN's ControlWindow camera handlers replaced by a standard
  orbit controller (`OrbitController`): left-drag orbit, right/middle-drag pan of the
  pivot (stays in orbit), wheel zoom, F reset. Root causes of "cannot rotate/move": SAPIEN
  rotates on right-drag, left-click picks, its orbit re-centres on the selected link origin
  every frame, and pan leaves orbit mode. Real-input test: orbit keeps distance to the
  pivot (< 1 mm), pan moves the pivot and orbiting continues around it, zoom 0.85^notch,
  a drag on the panel slider sets q without moving the camera.
* Browser GUI: overlays off by default; labels are callouts stacked above the object with
  leader lines (test asserts they are above the object top and not overlapping).
Tests: 75 unit, 28 integration, 22 GUI (13 browser + 9 ManiSkill window) pass.

### Addendum 5 — physics fixes (user report from the browser GUI)

Log: `switch to dynamics mode before running physics`, then `door_hinge=10.0 rad outside URDF
limits` on every tick. Causes and fixes (verified identical on physx_cpu and physx_cuda):
* UX: *Run physics* in kinematic mode was an error → now switches to dynamics. The single
  ambiguous "Input value" defaulted to a PD **position** target (10 → 10 rad) → split into
  *Force/torque [N·m|N]* and *PD target [rad|m]*; PD targets are clamped to the URDF limits and
  the clamp is reported (persistently) instead of raising every tick.
* Physics: "torque" mode kept the PD spring (k=40, re-targeted per control step), so it was
  not free dynamics (1 N·m·1 s: 0.598 rad vs ≥ 0.744 even with d=4); the config drive
  overwrote URDF damping (4.0 vs 0.1); PhysX's silent defaults (joint friction coefficient 0.05,
  link damping 0.05) were active; SAPIEN 3.0.3 never applies URDF friction. Now: passive joint =
  URDF damping only, free/PD drive switched at runtime, PhysX extras explicit (default 0).
* Validation (`tests/integration`): free torque vs closed form 0.17 %, PD vs ODE 0.2 mrad, limits
  hold under ±10 N·m, clamp note; browser test replays the user session with no errors.
Tests: 76 unit, 36 integration, 14 browser GUI pass.

### Addendum 6 — Franka Panda in the simulation (`robot:` config block)

* Env: any ManiSkill-registered agent via `robot.uid` (tested: `panda`), explicit
  `T_world_base` passed to `_load_agent`, keyframe/list `initial_qpos`; robot-free behaviour
  unchanged. ManiSkill's `balance_passive_force` (gravity disabled on robot links) applies.
* `sim/robot.py` RobotDriver: joints/limits/links from PhysX, action layout per sub-controller.
  Bug found and fixed while validating: the Panda gripper controller takes a **normalized**
  action ([-1,1] → [-0.01,0.04] m); sending metres made 0.04 m execute as 0.016 m.
* Dynamics: every control step calls `env.step(action)` with the robot targets; kinematic mode
  teleports with controller/drive targets synced. Snapshots carry robot q, targets, link poses.
* GUIs: browser shows the robot `.glb` meshes (verified to be in the URDF link frame) posed per
  snapshot, depth every frame for occlusion; robot sliders + initial pose in both GUIs.
* Tests (real PhysX, both backends): base pose, keyframe, 2 s hold drift < 1e-3, PD arm error
  < 2e-3 rad, gripper 0 / 0.03 m exact, teleport + hold; **contact**: scripted IK push opens the
  door 0 → 0.93 rad (CPU) / 0.96 rad (GPU) monotonically, approach without contact. Browser
  (headless): meshes posed from PhysX, slider teleport, PD tracking under physics, export.
* Not run: the ManiSkill desktop window with the robot (avoided opening windows on the user's
  display); run `python -m parttwin1d.cli.maniskill_gui --config configs/examples/hinged_box_panda.yaml`.
* Limits: gsplat images/exports show the object only; robot-in-image compositing for visual
  PPO observations is not implemented.

### Addendum 7 — roles: ManiSkill GUI default, web viewer for splats

* `parttwin gui` = ManiSkill viewer (was `maniskill-gui`, kept as alias): simulation, physics,
  robot, interaction. Initial view now frames object + robot.
* `parttwin web` = viser splat viewer (was `gui`): kinematic joints, sweep, render modes,
  calibrated exact-K view, overlays, export. Physics/robot panels, robot meshes and the dynamics
  half of the coordinator were removed (coordinator 487 → 311 lines); a `robot:` block is ignored.
* Training entry point: `PArtTwin-v1` registered with ManiSkill/gymnasium (`import parttwin1d.envs`),
  same env class as the GUI, `config_path` kwarg (JSON-serializable). Tested: 1 env physx_cpu,
  4 vectorized envs physx_cuda (obs [N,20] on cuda, actions [N,8]). No reward/PPO yet.
* Tests: 75 unit, 46 integration, 12 web viewer, 12 ManiSkill window (8 + 4 robot; real-mouse test
  opt-in, not run). The single-window regression now counts only windows of its own process.

### Addendum 8 — the real Doosan M0609 and the real camera rig

* Robot: `third_party/doosan-robot2` (DoosanRobotics, Apache-2.0, `243af5d`, branch `jazzy`)
  submodule; `parttwin1d.robots.doosan` registers ManiSkill agents `doosan_m0609`,
  `doosan_m0609_pointed_tip`, `doosan_m0609_bare_force_sensor` from a derived URDF (meshes
  resolved; `<dynamics friction="0"/>` gets explicit `damping="0"` because SAPIEN 3.0.3's loader
  crashed on the missing attribute; `ee` = link_6 origin, `tcp` = calibrated `T_ee_tcp` from the
  tool registry). Controllers `pd_joint_pos` (GUI), `pd_joint_delta_pos`, `pd_ee_pose`,
  `pd_ee_delta_pose`. ManiSkill's absolute `pd_ee_pose` takes intrinsic-XYZ Euler, not a rotation vector.
* Cameras: config cameras are ManiSkill sensor cameras (`_default_sensor_configs`, exact K via
  `intrinsic=`; OpenCV c2w converted once in `sim.env.sapien_pose_from_c2w`, shared with the
  viewer). Test: SAPIEN's intrinsic matrix = config K (< 1e-3 px, fx != fy, off-centre principal
  point) and its OpenCV extrinsic = inv(T_world_camera) (< 1e-5).
* `parttwin import-real` writes the config from `metadata/cameras.json` (+ `robot_tool.json`,
  `measurements.npz`) with provenance (paths, sha256, `OPERATOR_APPLIED_ROBOT_REGISTRATION_UNVERIFIED`)
  in the header. World = robot `base_link`. Robot q0 = IK of the first recorded EE pose.
* IK: SAPIEN/pinocchio damped least squares, warm-started per frame, checked by FK: 289/289
  frames of red fridge ep. 0 within 0.001 mm / 0.00005 deg, max joint step 0.012 rad.
* `parttwin real-check` (evidence, not calibration), red fridge ep. 0, frames 0/48/96/144/192/240/288
  x 3 cameras, robot pixels vs measured depth (object mask and invalid depth excluded):

  | variant | compared px | median abs residual | within 2 cm | within 5 cm |
  |---|---:|---:|---:|---:|
  | configured (flipped wrist) | 72 731 | 2.0 cm | 54 % | 87 % |
  | control: base +3 cm in y | 85 993 | 8.1 cm | 19 % | 67 % |
  | other wrist branch | 56 566 | 9.2 cm | 35 % | 56 % |

  Findings: (1) the first seed I used put the wrist on the wrong IK branch; the flange pose
  matched but the wrist housing did not (cam_001 frame 144: -12.6 cm). Both branches reach the
  same flange pose, so the recorded data cannot pick one; the measured depth can, and the
  flipped branch is now the default (`READY_QPOS`), with the branch scored on every run.
  (2) An EE offset along the tool axis was scanned (0-12 cm): the visual tip/flange alignment
  supports the registry's assumption ee = link_6 origin (d = 0); the depth metric alone was
  inconclusive for d because the compared pixel set changes with d. (3) Remaining residual is a
  few px of offset, consistent with the unverified registration, plus real geometry the model
  lacks (force sensor, adapter, cable).
* Stand-in object: the hinged-box fixture placed on the fridge (object-mask depth back-projected
  from the 3 cameras: x [-0.85, -0.51], y [0.03, 0.61], z [-0.03, 0.44] m).
* Dynamics: Doosan holds q0 for 2 s with 0 drift (ManiSkill passive-force balancing), tracks a
  joint step to 7e-5 rad in 3 s.
* Tests: unit 79 (+4); integration 51 incl. `test_real_rig.py` (sensor-camera K/pose, Doosan
  frames/q0/TCP offset, FK->IK round trip; with the dataset mounted: importer reproduces the
  committed config, real-check thresholds); ManiSkill window 14 (+2 Doosan: robot rendered,
  snap to each real camera). Not modelled: Inspire RH56 hand, force-sensor geometry; real
  objects have no URDF/per-link splats here yet.

### Addendum 9 — fixture axis triad removed

The RGB axis triad Gaussians (and the matching marker collision box in `model.urdf`) were
removed from the hinged-box fixture: they read as a fake reference frame in the scene. Base
PLY is now the four frame posts only; `generate_fixture.py` regenerated both PLYs (door SH
noise changes because the RNG stream is shared). Sections above that mention the triad and the
385-Gaussian base describe the earlier fixture.

### Addendum 10 — real red fridge with estimated physics + URDF Coulomb friction

* Asset: RigEuler3DGS Phase-5 sim asset of `final_red_fridge_episode_000000` (static 38 096 +
  moving 43 780 Gaussians, SH 3), status `BLOCKED_MISSING_PHYSICS` (no URDF, registration absent).
  Its capture world is the robot `base_link` (splats coincide with the object-mask depth of the 3
  calibrated cameras; renders overlay the real RGB), so T_world_root = identity.
* Trajectory index: `joint_trajectory.csv` `original_frame` = RGB-D output frame (25 Hz), i.e.
  robot sample = 2 x frame (checked against the real image timeline: door closes in frames 110-180).
* `examples/real/red_fridge_ep0/make_model.py` -> `model.urdf`, `physics.yaml` (provenance of every
  number). Bounding boxes were wrong twice: static.ply contains the room's corner wall and the door
  has stray Gaussians inside the cabinet; an axis-aligned 14 cm door box jammed the tool (90 N contact,
  door dragged open on retraction). Now: door = PCA slab (0.065 x 0.275 x 0.487 m, 17.6 deg inside its
  link frame), cabinet = hollow box aligned with the closed door, depth < 0.40 m (room wall excluded).
* Estimated (not measured): door 1 kg, hinge Coulomb friction 0.2 N·m (> max gravity torque 0.10 N·m
  about the 5.6 deg-tilted axis; the real door holds its angle), viscous 0.02 N·m·s/rad, stops
  [-1.086, 0.833] rad (closed = reconstruction plateau, open = 110 deg).
* Simulator change: URDF `<dynamics friction>` F > 0 is now Coulomb friction: a velocity drive to 0
  (damping 100) capped at F, integrated implicitly by PhysX (sticks below F); viscous URDF damping
  moves to the child link's PhysX damping (lambda = c / I_axis). ArticulationDriver restores this
  passive drive after PD use. The hinged-box fixture's never-simulated `friction="0.01"` was set to 0
  so its analytic viscous tests keep their meaning.
* `parttwin1d.sim.replay`: recorded EE poses -> IK -> pd_joint_pos at 50 Hz, object free. Red fridge:
  door angle mean |error| 0.014 rad, max 0.077 rad vs the reconstruction, end 0.833 vs 0.835, stays shut
  for 2 s after the robot retracts; robot tracking error <= 0.022 rad.
* `parttwin import-real --object-urdf --object-asset` builds the config for a real asset.
* Tests: integration 54 (+3: Coulomb stick/slide on the fixture, red fridge replay); GUI 16 (+2:
  red fridge from each real camera, released door held by friction in the GUI's physics mode).

### Addendum 11 — static room background for every real dataset

* Asset: 3DGS of one empty-room snapshot (307 136 Gaussians, SH 3) captured with two rig cameras,
  frame base_link (`SINGLE_SNAPSHOT_RELATIVE_REFINEMENT_BASE_ANCHOR_UNVERIFIED`). Camera names differ
  from the rigs: capture cam_000 = rig cam_001, capture cam_002 = rig cam_002 (`camera_map` in the
  spec). Same physical cameras in every session except fridge_plastic: edge phase correlation of
  real images 0-2 px, edge NCC 0.58-0.73 vs 0.26-0.31 for mismatched cameras.
* Rigs (118 episodes with metadata): 7 x 2026-10-21 (calibration = the capture's cam_000 exactly),
  110 x final_* (= G x 2026-10-21, G the operator base registration), fridge_plastic (re-mounted,
  ~28 deg).
* Calibration conflict: the capture refined cam_002 by 20.5 mm / 3.92 deg relative to cam_000; the
  datasets keep the rig pose. Evidence for the rig pose: robot real-check in cam_002 |r| 1.1-1.2 cm
  (rig) vs 2.5-4.5 cm (capture's refined pose). No rigid placement fits both views (geometric
  reprojection least squares: anchored 0 / 38-44 px, best compromise 25 / 14.5 px). A photometric
  6-DoF pose optimisation was tried and rejected (flat, biased loss on texture-poor walls: 98 mm /
  13.8 deg drift).
* Fix: `parttwin refit-background` (`assets/background_refit.py`): capture cameras re-posed onto the
  mapped rig cameras (reference black_box_20261021_161154: cam_000 unchanged, cam_002 moved 20.5 mm /
  3.92 deg), all Gaussian parameters fine-tuned 3000 it. on the capture's 2 images (L1 + SSIM +
  0.05 metric depth, no densification; 98 s): cam_002 L1 0.051 -> 0.0004, DSSIM 0.18 -> 0.001;
  cam_002 depth residual 18 mm (= the 17 mm session-to-session depth disagreement of that camera).
* Placement (`assets/background.py`): T_world_bg = T_world_rigcam(cam_001) @ inv(T_bg_cam(cam_000));
  both cameras now agree exactly (0.00 mm / 0.000 deg) for all 117 regular episodes; fridge_plastic
  is detected (327 mm / 27 deg) and falls back to identity with a warning.
* Result vs real frame-0 images (static scene, object masked): shift 0-2 px and edge NCC 0.56-0.71
  in cam_001 and cam_002 for final_* and 2026-10-21 episodes (one 16 px phase-correlation outlier,
  matchbox cam_002) - the same range as two real images of the same camera.
* Wiring: config `background: {ply, T_world_ply}`; renderer pseudo-link `__background__` (static,
  same single rasterization call, excluded from camera framing, `set_link_visible`); ManiSkill GUI
  and web viewer toggles; `import-real --background` (default on).
* Tests: unit 82 (+3 placement), integration 58 (+4: static layer, alignment in cam_001/cam_002,
  both cameras agree), ManiSkill GUI 17 (+1 toggle), web 12.

### Addendum 12 — background grounded on the object (vertical offset)

* Symptom: in the red fridge scene the camera-aligned background table cut through the fridge's
  lower body (fridge sinking into the table).
* Heights at the fridge (world = base_link): background table +2.8..+5.4 mm (RANSAC, 0.6-0.7 deg
  tilt); real table from the episode's depth ~-40 mm; fridge splats / collision bottom -70.3 mm.
  Renders at table height (dz 0 / -40 / -76 mm) show the fridge's red bottom rim fully only at -76 mm,
  i.e. the lowest fridge splats are its base, not a reflection.
* `assets/background.py`: `object_support_point` (centre of the lowest face of the root link's box
  collisions), `table_height` (horizontal-plane RANSAC on the background near a point),
  `ground_on_object` (vertical shift). `import-real` applies it when a real object URDF is given.
  Red fridge: dz -75.8 mm, residual 0.00 mm (test: < 2 mm).
* Rejected alternative: scaling the background about a camera centre (keeps that view aligned)
  would need s = 1.11-1.18, far beyond the ~4 % session-to-session depth disagreement.
* Cost: the fridge and room reconstructions disagree by ~7 cm in depth; grounding fixes contact
  but the room no longer matches the real images (edge NCC 0.06, cam_001 34 px). Camera-aligned
  placement remains available (`--no-ground-background`, and the stand-in config).
* Fixed on the way: cabinet wall names in make_model.py were swapped (top/bottom) because the
  asset's hinge axis points down; geometry unchanged.
* Tests: unit 83 (+1), integration 59 (+1 grounding), ManiSkill GUI red fridge 3.

### Addendum 13 — robot in the calibrated-camera exports

* The ManiSkill GUI window always showed the robot (SAPIEN meshes composited with the splats), but
  the "Export" snapshot's calibrated-camera images (`cam_XXX_rgb/depth/linkid`) came from gsplat
  only, so the robot was missing there.
* `rendering/robot_layer.py`: the robot is rendered by SAPIEN from the env's sensor camera of the
  same name (exact K and pose), restricted to robot links by per-link segmentation, and merged
  per pixel by depth (`composite_robot`): RGB, alpha, depth and link id (label `robot`). Export
  metadata records `"robot": "SAPIEN sensor camera, depth-composited"`.
* Test: GUI export with the arm at the recorded pose of RGB-D frame 192: robot pixels in cam_001 /
  cam_002 above 20 000 / 10 000 (real-check measured 42 197 / 26 637), depth finite on all of them.

### Addendum 14 — the other real objects

* Assets (RigEuler3DGS, episode 0 each): black_box (revolute lid), light_blue_box (prismatic drawer),
  matchbox (tray; reconstructed as a far-pivot revolute), orange_suitecase (telescopic handle; far-pivot
  revolute), red_fridge. All BLOCKED_MISSING_PHYSICS. wooden_box has no exported asset.
* `assets/object_model.py` + `parttwin build-object`: kinematics unchanged; static splats restricted
  to the voxel-connected cluster touching the part (room walls dropped); body = hollow gravity-aligned
  box, open face = the one the closed part covers (lid/door) or leaves through (part inside the body:
  drawer/tray/handle); closed stop = observed end nearest the body (checked against the first/last
  real frames for every object); mass 120 kg/m^3 x part box; friction > 1.3 x gravity load only if
  the part rests away from its stop before the robot touches it (suitcase handle: 0.167 N·m).
* Contact from the robot data: (1) free-space carving - no recorded tool-tip position may lie inside
  the part box (black box: shrunk 48 mm on two faces); (2) a 3x3x2 cm contact pad at the observed
  contact point (median tip position in the part frame while it moves), thin side along the part's
  motion there. Box growth towards the tip was tried first and rejected (it grew the drawer's
  bottom face, which cannot push it along the rail).
* Simulator changes: twin self-collision disabled (part vs body is the joint stops' job), twin links'
  max depenetration velocity 0.1 m/s (no ejection on a tool resting against a part at t=0), object
  initial q = first trajectory frame (was the asset anchor q=0: the black-box lid started open).
  Background grounding is now opt-in (`--ground-background`, used for the fridge only).
* Replay (recorded robot motion, part free): mean |err| fridge 0.014 rad, drawer 0.010 m, matchbox
  0.024 rad, suitcase 0.020 rad; robot tracking <= 0.026 rad. Black box: the tool tip drifts 59 mm in
  the lid frame while the lid moves, i.e. the reconstructed hinge does not explain the tool path;
  flagged, no pad, the lid is not opened in simulation.
* Tests: integration +5 (`test_real_objects.py`), all suites green (unit 83, integration 64,
  GUI 30).

