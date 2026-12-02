# Implementation report: visual RL for closing the red fridge

Spec: `CODEX_PARTTWIN1D_RED_FRIDGE_VISUAL_RL.md`. Status: **pipeline implemented, gates T01-T18 executed, both
methods smoke-trained; the comparative 5-seed experiment has NOT been run** (command and projected time below).

## 1. Source, dependencies, hardware

* Base commit `3d0351f15d3b6fd44db5a49b022905d5c1b4b2f7` plus uncommitted working-tree changes (real-object
  configs, replay / robot-branch CLIs; listed by `git status`). Submodules unchanged (ManiSkill
  `a4a4f927…`, gsplat `937e2991…`).
* Imported versions (`runtime_provenance.json` of every run): torch 2.11.0+cu128, ManiSkill 3.0.1, SAPIEN 3.0.3,
  gsplat 1.5.3, numpy 2.4.6. **Added**: `tensorboard==2.21.0` (`requirements/rl.in`; the install changed no pinned
  package - checked with `pip install --dry-run` and the versions above afterwards).
* Hardware used: **NVIDIA RTX 4070 Laptop, 8 GB** (not the RTX 5090 32 GB of the spec). All benchmarks and batch
  choices below are for this GPU.

## 2. New / modified files

New: `src/parttwin1d/tasks/{__init__,close_fridge}.py`, `robots/tcp_controller.py`,
`sim/{domain_randomization,physics_validation}.py`, `rendering/{batched_renderer,cropped_camera}.py`,
`rl/{__init__,config,observations,vec_env,networks,rollout_buffer,ppo,train,evaluate,export_policy,benchmark,preflight,debug_views}.py`,
`configs/rl/{red_fridge_task,ppo_rgb,physics_informed,broad_dr,nominal,evaluation}.yaml`, `scripts/rl/*.sh`,
`tests/rl/*` (+ `_gpu_checks.py`), `docs/rl/{README,IMPLEMENTATION_REPORT}.md`, `requirements/rl.in`.
Modified: `rendering/robot_layer.py` (added `BatchedRobotLayer`, `composite_batched`; single-env API unchanged),
`envs.py` (also registers `PArtTwinCloseFridge-v1`), `.gitignore` (`runs/`). GUI code untouched.

## 3. Design choices and divergences from the spec

| topic | choice | reason |
|---|---|---|
| task env | subclass of the existing twin env (same URDF loader / passive dynamics), registered as `PArtTwinCloseFridge-v1` (max 500 low-level steps = 100 policy steps) | no duplicated loader; the policy-level wrapper `rl.vec_env.FridgeVecEnv` builds the env directly (no gym TimeLimit) |
| Cartesian control | own batched GPU FK + DLS IK (torch, float64) instead of ManiSkill's GPU `pd_ee_pose` | ManiSkill's GPU IK needs `pytorch_kinematics` (not installed); own IK gives one exact absolute target per policy step (FK = pinocchio within 1.2e-6) |
| per-env physics | per-scene PhysX objects set in `_load_scene` before GPU init; refreshed by synchronized reconfiguration (every 2 rollouts, 0.4 s) | GPU mass / inertia cannot change after init; reconfiguration is cheap and memory-stable (measured) |
| physical model | J via inertial scaling (mass, inertia x k), c via zero-stiffness force drive; Coulomb fixed 0 | identified Td = 0; PhysX joint "friction" is a dimensionless coefficient (passing N m would be wrong, it now raises) |
| rendering speed | exact projection cache + lossless frustum culling | identical output (max diff 0) vs gsplat's `rasterization`; static parts never re-projected |
| validation | in the training pool at a reconfiguration boundary (nominal physics, fixed starts) | no second visual pool (8 GB) |
| force terms | `w_force = w_unsafe = 0`, `force.validated: false` (config refuses penalties until validated) | contact forces are read (500 Hz) and logged, but no validated threshold exists yet (scripted nominal pushes peak at 100-144 N, impacts) |
| physics-informed spread | heuristic +-10 % J, +-20 % c | the asset has no identification confidence region (see 4) |
| broad prior | log-U J 0.02-0.5 kg m^2, c 0.005-0.5 N m s/rad (generic door prior J_g 0.1, c_g 0.05; spec 0.2-5x / 0.1-10x) | not centred on the identification; covers it |

## 4. Authoritative asset and physical parameters

Asset: `assets/real_objects/final_red_fridge_episode_000000/v000` (forceartgs g9 estimated joint-dynamics asset;
`--asset-root` / `$PARTTWIN_FRIDGE_ASSET`, hashes checked). Sim URDF: `examples/real/red_fridge_estimated/model.urdf`
(generated from the asset, adds collision OBBs, stops, static inertial).

| quantity | value | status |
|---|---|---|
| hinge inertia J | 0.3809262 kg m^2 | identified (STATUS.json `M`, M_general_rollout_fit) |
| viscous damping c | 0.0381981 N m s/rad | identified |
| Coulomb Td | 0 | identified |
| door mass / COM / tensor | 1e-6 kg / on the axis / (J/2, J/2, J) | placeholder / assumed completion (no effect on the joint) |
| gravity | on, zero torque (COM on the axis) | identification used gravity zero |
| q_closed / q_open_reference | -0.656532 rad (lower stop) / 0 rad | closed plateau of the joint states / recording start |
| upper stop | 1.263 rad | assumed (110 deg) |
| labels | FIT_TO_DEMONSTRATION, not PHYSICAL_TWIN; PhysX rmse/sigma 80.4 | **publication mode blocked** |
| effective (read back, every env) | J and c equal requested (rel < 1e-6), stiffness 0, armature 0, force mode | T06 |

No parameter confidence region exists: the asset's uncertainty is a per-time q sigma; the rest-to-rest
comparison lists candidate fits J 0.24-0.40, c 0.033-0.17 at rmse/sigma 80-94. The physics-informed spread is
therefore a labelled heuristic.

Camera / crop: `cam_001`, calibrated 640x480, ROI (236, 139, 336, 336) -> 84x84 (exact x4 block for the real-image
adapter), `K_crop = [[125.284, 0, 21.0], [0, 125.276, 25.25], [0, 0, 1]]`. Controller: 10 mm per policy step
(Euclidean bound), workspace box x [-0.95, -0.30], y [-0.30, 0.55], z [0.15, 0.60] m, fixed tool orientation
(rotvec 1.1831, -1.6621, -1.7679 = demonstration), 4 DLS iterations, PD Kp 1e3 / Kd 1e2 (agent), 500 / 50 / 10 Hz.

## 5. Tests (T01-T18)

`PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/rl`: **34 passed, 0 failed, 0 skipped** (64 s).
`python -m pytest -q tests/rl` (CPU): 24 passed, 10 skipped (GPU gates, opt-in).
Existing suite `PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -q tests --ignore=tests/rl --ignore=tests/gui`:
**155 passed** (unit + GPU integration incl. the red-fridge replay regression). Browser GUI tests not run.

| ID | evidence |
|---|---|
| T01 | hashes match; tampered / missing STATUS -> problems; missing root -> exit; publication blocked (3 reasons) |
| T02 | 155 existing tests pass (GPU integration enabled) |
| T03 | FK vs pinocchio < 1e-5; delta applied once, norm bound, workspace clip, unreachable target -> hold; free-space lag 2.5 mm at 70 mm/s, not accumulating, settles < 0.5 mm |
| T04 | scripted physical-contact pusher closes 8/8 manifest starts (2.2-3.5 s), release removes tool contact, door stays closed (max err 3.6e-7 rad over 1 s dwell) |
| T05 | partial reset of 2/6 envs: untouched robot / door state, frames, counters, controller targets unchanged (found and fixed: ManiSkill 3.0.1 rewrote untouched envs' joint targets) |
| T06 | effective J, c per env = requested (rel < 1e-6), stiffness 0, armature 0 |
| T07 | torque push / coast / rest per env for J 0.019-1.9, c 0.0038-0.5: push within (n+1)/n semi-implicit Euler bias (0.66 %), decay rate c/J within 0.9 %, rest drift 1e-8 rad; CPU = GPU |
| T08 | seeded reproducible IDs, supports, family statistics, independent streams, invalid inertia rejected |
| T09 | K_crop projection exact (1e-9 px); gsplat landmark centroids < 0.05 px; real adapter block mean |
| T10 | batched vs reference renderer, 5 door angles: RGB MAE 0/255, PSNR 120 dB, depth err 1.2e-7 m; cache / culling bit-identical |
| T11 | per-env robot masks differ for different robot poses; live link pose = door geometry (1e-4); composite wins |
| T12 | actor {rgb [B,84,84,9] uint8, proprio [B,22]}, chronological frames, finite, no privileged keys |
| T13 | actor output bit-identical under arbitrary critic inputs / critic weights; disjoint parameters |
| T14 | progress sign, reach gating, transient closure and substep excursions break the hold, success once, timeout = truncation |
| T15 | GAE = hand computation with mixed terminated / truncated / partial resets; logp on the raw sample; finite updates |
| T16 | smoke runs of both methods (section 7) |
| T17 | exported TorchScript == eager (max 0), deterministic, bounded, no critic parameters |
| T18 | resolved-config diff of the two smoke runs (section 7) |

## 6. Throughput and memory (RTX 4070 Laptop 8 GB, `runs/benchmark/benchmark.md`)

| B | ms / policy step | physics | IK | 3DGS + composite | robot layer | inference | transitions/s | incl. PPO update | peak torch GiB | device MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 149 | 112 | 17 | 11 | 0 | 1.1 | 7 | 7 | 0.26 | 2195 |
| 4 | 212 | 167 | 15 | 20 | 1 | 1.4 | 19 | 19 | 0.79 | 3039 |
| 16 | 341 | 227 | 16 | 82 | 2 | 2.1 | 47 | 47 | 2.00 | 4503 |
| 32 | 300 | 144 | 16 | 128 | 5 | 1.4 | 107 | 105 | 2.01 | 4931 |
| 48 | 371 | 143 | 15 | 200 | 6 | 1.6 | 129 | 127 | 2.06 | 5253 |
| 64 | 447 | 145 | 15 | 272 | 6 | 1.8 | 143 | 140 | 2.19 | 5383 |
| 96 | 661 | 193 | 16 | 433 | 9 | 2.7 | 145 | 142 | 2.44 | 5901 |
| 128 | 695 | 144 | 15 | 514 | 12 | 3.1 | 184 | 180 | 2.68 | 6162 |

Per env 774,074 Gaussians after lossless culling (static 237k of 241k, RigEuler background 354k of 783k, door
183k). Physics (50 PhysX GPU steps per policy step) is ~145 ms independent of B; the 3DGS cost is ~4 ms per env
(tile intersection, sort and rasterization of 774k Gaussians; the projection cache removes only ~15 %).
Selected `num_envs: 128` (6.2 of 8.2 GB device memory, 25 % headroom); 256 not attempted.

## 7. Executed smoke runs (T16, T18) - NOT experimental results

Command (spec 10, step 4), seed 1, 16 envs, 32,768 policy transitions each, development mode (labels SMOKE, DEVELOPMENT):

| | physics_informed | broad_dr |
|---|---|---|
| wall clock | 8.6 min | 8.4 min |
| transitions/s (16 envs, incl. updates, validation, reconfiguration) | 56-72 | 56-72 |
| unique physical samples / reconfigurations | 128 / 7 | 128 / 7 |
| training success, rollouts 1 / 3 / 5 / 16 | 0.00 / 0.79 / 1.00 / 1.00 | 0.00 / 0.69 / 0.90 / 1.00 |
| nominal validation (16 fixed starts), rollout 10 and 16 | 1.00, 1.00 | 1.00, 1.00 |
| export equivalence (eager vs TorchScript) | max diff 0, no critic | max diff 0, no critic |

Outputs: `runs/red_fridge_smoke/<method>/seed_1/` (resolved config, manifests, `physical_samples.jsonl`,
`reset_samples.jsonl`, `metrics.jsonl`, TensorBoard, `checkpoints/{best,last}.pt`, `actor_export/`).
T18: `python -m parttwin1d.rl.config --fairness runs/red_fridge_smoke/physics_informed/seed_1
runs/red_fridge_smoke/broad_dr/seed_1` -> no differences outside the DR section and run identity.

Smoke-scale common evaluation (`--checkpoint last --episodes 32`, deterministic, release on; same 32 balanced
starts and held-out samples for both):

| distribution | method | success | after release | time to close | peak tool-door force |
|---|---|---|---|---|---|
| nominal | physics_informed | 1.00 | 1.00 | 2.96 s | 300 N |
| nominal | broad_dr | 1.00 | 1.00 | 2.94 s | 271 N |
| identification region | physics_informed | 1.00 | 1.00 | 2.95 s | 339 N |
| identification region | broad_dr | 1.00 | 1.00 | 2.94 s | 289 N |
| broad stress | physics_informed | 1.00 | 0.97 | 2.99 s | 329 N |
| broad stress | broad_dr | 1.00 | 1.00 | 2.98 s | 285 N |

Debug images: `runs/debug_views/` (ROI on the real frame and on the full-resolution sweep, 84x84 sweep crops, real
vs simulated crop side by side; `python -m parttwin1d.rl.debug_views --episode assets/replay/final_red_fridge_episode_000000`).

## 8. Findings that block a meaningful final comparison (unresolved)

1. **The task saturates.** From the current reset distribution (door 40-100 % open, TCP 3-8 cm in front of the
   pushing patch) both methods reach 100 % success after ~14k transitions and on every evaluation distribution,
   including broad stress. With this start set the comparison cannot separate the methods. Options (one shared
   change, decided before the comparison): starts farther from the door / outside the pushing patch, larger
   TCP-start variation, a smaller success tolerance or a time-to-close / force-based primary metric.
2. **Contact forces are not regulated.** Learned policies peak at 270-340 N on the door (scripted pusher 100-144 N),
   sampled at 500 Hz as impulse / dt. The force penalty is disabled (no validated threshold); until a simulation
   threshold is validated and `force.validated` is set, force results are reported, not optimized.
3. **No identification uncertainty.** The physics-informed spread is the spec's heuristic; the asset is
   FIT_TO_DEMONSTRATION with rmse/sigma 80. Publication mode is blocked by design.
4. Throughput on this 8 GB laptop GPU (below) makes the full 20M x 10 runs take about two weeks.

## 9. Reproduce

```bash
conda activate parttwin_sim && cd ~/PArtTwin1D
export PARTTWIN_FRIDGE_ASSET=$PWD/assets/real_objects/final_red_fridge_episode_000000/v000
python -m parttwin1d.rl.train --preflight --task-config configs/rl/red_fridge_task.yaml --asset-root "$PARTTWIN_FRIDGE_ASSET"
PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/rl
python -m parttwin1d.rl.benchmark --num-envs 1 4 16 32 64 128 256
SEEDS="1 2 3 4 5" TIMESTEPS=5000000 bash scripts/rl/train_ours.sh
SEEDS="1 2 3 4 5" TIMESTEPS=5000000 bash scripts/rl/train_baseline.sh
bash scripts/rl/evaluate_all.sh
python -m parttwin1d.rl.export_policy --checkpoint runs/red_fridge/physics_informed/seed_1/checkpoints/best.pt
```

Projected wall clock on the RTX 4070 Laptop (measured ~180 transitions/s at 128 envs incl. PPO updates, ~8 %
validation / reconfiguration overhead -> ~165/s): 5M transitions ~8.5 h per run, 10 runs ~3.5 days; 20M ~34 h per
run, 10 runs ~14 days; evaluation (100 episodes x 3 distributions, best + last) ~3 h for all 10 runs. Not executed.
Missing user inputs for a publication run: identification uncertainty samples for J, c (and their correlation),
independently justified broad absolute bounds, validated simulation force thresholds.

