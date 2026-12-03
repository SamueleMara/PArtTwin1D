# Visual RL: closing the real red fridge (PArtTwinCloseFridge-v1)

Two policies with identical cropped-RGB NatureCNN actors, privileged-state critics, PPO code, robot control,
reward, reset distribution and budgets. The **only** difference is the distribution of the door's physical
parameters:

| method | J (kg m^2) | c (N m s/rad) | config |
|---|---|---|---|
| `physics_informed` (ours) | U(0.9, 1.1) x 0.38093 (identified) | U(0.8, 1.2) x 0.038198 (identified) | `configs/rl/physics_informed.yaml` |
| `broad_dr` (baseline) | log-U(0.02, 0.5), generic prior J_g = 0.1 | log-U(0.005, 0.5), generic c_g = 0.05 | `configs/rl/broad_dr.yaml` |

Coulomb friction is fixed at the identified Td = 0 in both. J is realized physically (door mass and inertia
scaled by k = J / J_identified, COM fixed), c as the joint's zero-stiffness damping drive. Samples are fixed per
environment between synchronized reconfigurations (every 2 rollouts), applied to the per-scene PhysX objects
before GPU initialization and read back (`physical_samples.jsonl`).

Both ranges are **development settings** (see the implementation report): the asset has no identification
confidence region (labels `FIT_TO_DEMONSTRATION`, not `PHYSICAL_TWIN`), so `--publication` runs fail closed.

## Commands

```bash
conda activate parttwin_sim
cd ~/PArtTwin1D
export PARTTWIN_FRIDGE_ASSET=$PWD/assets/real_objects/final_red_fridge_episode_000000/v000

# 1. preflight: asset hashes / identified vs sim consistency, reset manifest, scripted contact closure + release
python -m parttwin1d.rl.train --preflight --task-config configs/rl/red_fridge_task.yaml --asset-root "$PARTTWIN_FRIDGE_ASSET"

# 2. tests (CPU), then the GPU gates (PhysX + gsplat)
python -m pytest -q tests/rl
PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/rl

# 3. throughput / memory per num_envs (stops at the first OOM) -> runs/benchmark/benchmark.md
python -m parttwin1d.rl.benchmark --task-config configs/rl/red_fridge_task.yaml --num-envs 1 4 16 32 64 128 256

# 4. smoke runs, identical except the method
for method in physics_informed broad_dr; do
  python -m parttwin1d.rl.train --task-config configs/rl/red_fridge_task.yaml --ppo-config configs/rl/ppo_rgb.yaml \
    --dr-config configs/rl/${method}.yaml --asset-root "$PARTTWIN_FRIDGE_ASSET" --seed 1 --num-envs 16 \
    --total-timesteps 32768 --smoke
done

# 5. comparative runs (same NUM_ENVS and budget for both); scripts loop over SEEDS
SEEDS="1 2 3 4 5" TIMESTEPS=5000000 bash scripts/rl/train_ours.sh
SEEDS="1 2 3 4 5" TIMESTEPS=5000000 bash scripts/rl/train_baseline.sh

# 5b. overnight: both methods, one seed, alternating 1M-transition stages (--resume; a crashed stage is resumed
#     from checkpoints/last.pt up to MAX_RETRIES=3 times), then the evaluation
#     (TWO_CAMS, SEED, TIMESTEPS per method = 3M, STAGE = 1M, NUM_ENVS, OUT_ROOT, EVAL=0 to skip the evaluation)
bash scripts/rl/train_overnight.sh
# same with the actor seeing cam_001 AND cam_002 (runs/red_fridge_two_cams/); 8 GB GPU: NUM_ENVS=64
TWO_CAMS=1 NUM_ENVS=64 TIMESTEPS=1500000 STAGE=500000 bash scripts/rl/train_overnight.sh
# velocity control + force penalty + rest-to-rest (runs/red_fridge_velocity/), same env vars
bash scripts/rl/train_velocity_overnight.sh

# 6. common evaluation (best and last checkpoints; same scenarios and held-out samples for every policy)
bash scripts/rl/evaluate_all.sh                      # RUNS_ROOT=runs/red_fridge by default

# actor export from any checkpoint (also written automatically at the end of training)
python -m parttwin1d.rl.export_policy --checkpoint runs/red_fridge/physics_informed/seed_1/checkpoints/best.pt
```

Other flags of `parttwin1d.rl.train`: `--sim-backend physx_cpu` (single-env CPU diagnostic), `--state-debug`
(state-only actor, diagnostic only, `runs/red_fridge_state_debug/`), `--resume` (from `checkpoints/last.pt` at a
fresh episode boundary), `--num-envs`, `--render-chunk`, `--no-tensorboard`, `--publication`.
TensorBoard: `tensorboard --logdir runs/red_fridge`.

## Optional second camera

`configs/rl/red_fridge_task_two_cams.yaml` (`extends: red_fridge_task.yaml`, only `observation.extra_views`
differs) adds `cam_002` with a fixed ROI x 190, y 60, 420 x 420 px (5 x 84; door sweep + demonstration TCP path).
Per frame the views are concatenated along channels (`rgb [B,84,84,9V]`, channel = s*3V + v*3 + c); the actor
has one NatureCNN per view (separate weights) and concatenates the features. Single-camera checkpoints are
unchanged. Runs go to `runs/red_fridge_two_cams/`; train, evaluate and the scripts take `--task-config` /
`TASK_CONFIG`, and evaluation refuses a task config whose cameras differ from the policy's. Both methods of a
comparison must use the same task config. Cost (RTX 4070 Laptop, 8 GB): 3DGS rendering is per view, so
~86 transitions/s at 64 envs (7.5 GB device memory); 128 envs run out of memory (96 envs: 7.9 GB, too close).
Debug images per camera: `python -m parttwin1d.rl.debug_views --task-config configs/rl/red_fridge_task_two_cams.yaml
--episode assets/replay/final_red_fridge_episode_000000 --out runs/debug_views_two_cams`.

## Velocity control, force penalty, rest-to-rest

`configs/rl/red_fridge_task_velocity.yaml` (`extends: red_fridge_task.yaml`; only `control`, `reward`, `force`,
`success` differ; same cam_001 ROI, proprio, reset manifest, horizon). Deployment inputs stay robot joint state
(+ TCP pose by FK, previous action) and cam_001; the export's `preprocessing.json` lists them (`deployment_inputs`).

- **Action**: TCP linear velocity `v_des = a * 0.10 m/s` (Euclidean bound; demonstration `vel_cmd` peak 0.080 m/s),
  fixed tool orientation. The commanded velocity follows `v_des` with `||dv/dt|| <= 1.0 m/s^2` (demonstration peak
  0.64 m/s^2), continuous across policy steps; zero action ramps to rest in 0.1 s. The real-robot driver must apply
  the same limiter. Low level (`TcpVelocityController`, 50 Hz): resolved-rate DLS on a joint reference re-anchored at
  the measured joints every policy step (no wind-up under contact), URDF joint speed limits, ManiSkill
  `pd_joint_pos_vel` (position target + velocity feed-forward).
- **Force**: `-1.0 * min(relu(F - 15 N) / 15 N, 20)` per policy step on the peak tool-door contact force (500 Hz;
  the cap only guards against PhysX impulse outliers, F >= 315 N); `-0.5` per step with unintended contact > 1 N
  (any arm link, or the tool on the fridge body). Threshold source: demonstration wrench, |F| peak 5.6 N, p95 0.36 N
  (`force.source`; development values, `validated: false`). A first run with `w_force: 0.1`, cap 10 (at most -1 per
  step) learned 160-215 N impacts: the penalty was negligible against the success bonus.
- **Rest-to-rest**: episodes start at rest (manifest); `-10 * ||qd_robot||` (rad/s) and `-10 * |qd_door|` at the last
  step of every episode; `-1 * ||qd_robot||` at every step while the door is closed (dense stop signal); stable
  success additionally needs `max |qd_robot| < 0.02 rad/s` during the 0.5 s hold.
- Checkpoints carry `controller.type: tcp_velocity`; evaluation refuses a task config with another control mode.
- Scripted check (CPU PhysX, nominal physics; constant-speed pusher, closes then stops):

  | push speed | time to close | peak tool-door force | force term | episode return |
  |---|---|---|---|---|
  | 0.100 m/s | 2.1 s | 189 N | -21.9 | -8.3 |
  | 0.050 m/s | 3.1 s | 59 N | -2.9 | +10.8 |
  | 0.030 m/s | 4.5 s | 35 N | -1.4 | +12.3 |
  | 0.015 m/s | 8.6 s | 27 N | -0.8 | +12.6 |

  Final robot joint speed <= 8e-4 rad/s, release holds. The simulated contact peak stays above 15 N even at
  1.5 cm/s (stiffer than the real contact, demonstration peak 5.6 N), so the force term rewards slow approaches
  but rarely reaches 0.

## Task in one paragraph

Policy at 10 Hz: action `a in [-1,1]^3` = TCP translation in the robot base frame, x 10 mm, Euclidean norm
bound, fixed tool orientation (the demonstration's, constant within 0.06 deg). One absolute joint target per
policy step from GPU DLS IK on the measured TCP, held for 5 control steps (50 Hz, `pd_joint_pos`, 500 Hz
physics). The door moves only through tool contact. Observation (actor): 3 stacked 84x84 RGB crops of
`cam_001` (ROI x 236, y 139, 336 x 336 px of the calibrated 640x480 image; 3DGS fridge + RigEuler background +
SAPIEN robot, depth-composited) + 22 proprio values. Reward: closing progress on
`e = |q - q_closed| / |q_open - q_closed|`, reaching potential to a pushing patch on the door's exterior face
(gated off once closed), success bonus once, smoothness and time penalties; force terms disabled until force
thresholds are validated. Success: `|q - q_closed| < 0.035 rad`, `|qd| < 0.05 rad/s` for 5 consecutive policy
steps (substep excursions included). Horizon 10 s (truncation). Evaluation adds a standardized release
(retract 5 cm along the door normal, then 1 s dwell).

## Files

```
src/parttwin1d/tasks/close_fridge.py        task env (PArtTwinCloseFridge-v1), door geometry, reward/success, contacts, reset manifest
src/parttwin1d/robots/tcp_controller.py     batched GPU FK / DLS IK, TCP delta and TCP velocity controllers
src/parttwin1d/sim/domain_randomization.py  distributions, sampler (physics RNG stream), per-scene application + readback
src/parttwin1d/sim/physics_validation.py    robotless torque-response checks
src/parttwin1d/rendering/cropped_camera.py  ROI intrinsics, real-image adapter
src/parttwin1d/rendering/batched_renderer.py batched 3DGS (one rasterization per chunk, projection cache, frustum culling)
src/parttwin1d/rendering/robot_layer.py     + BatchedRobotLayer / composite_batched (per-env link ids)
src/parttwin1d/rl/{config,observations,vec_env,networks,rollout_buffer,ppo,train,evaluate,export_policy,benchmark,preflight}.py
configs/rl/{red_fridge_task,red_fridge_task_two_cams,red_fridge_task_velocity,ppo_rgb,physics_informed,broad_dr,nominal,evaluation}.yaml
scripts/rl/{preflight,benchmark_rendering,train_ours,train_baseline,train_overnight,train_velocity_overnight,evaluate_all}.sh
tests/rl/  (T01-T18; GPU gates opt-in with PARTTWIN_RUN_GPU_TESTS=1)
```

Run outputs (never committed): `runs/red_fridge*/<method>/seed_<s>/` with `resolved_config.yaml`,
`asset_manifest.json`, `runtime_provenance.json`, `physical_samples.jsonl`, `reset_samples.jsonl`,
`metrics.jsonl`, `checkpoints/`, `actor_export/`, `validation/`, `eval/`.
