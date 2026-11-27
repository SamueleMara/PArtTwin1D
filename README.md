# PArtTwin1D

Beyond Appearance: Physically Predictive Articulated Digital Twins from One Demonstration.

This repository loads a user-supplied **articulated URDF** into **ManiSkill 3 /
SAPIEN PhysX** (no robot), attaches **per-link trained 3D Gaussian PLYs**, renders
them with **gsplat**'s CUDA rasterizer from the **live PhysX link poses**, and
serves a **live interactive 3D browser GUI** (viser + nerfview) with joint
sliders, kinematic playback, physics stepping, overlays and exports.

## Quick start (existing `parttwin_sim` env)

```bash
conda activate parttwin_sim
cd ~/PArtTwin1D
bash scripts/bootstrap_submodules.sh            # once: conda hooks + submodules + editable installs + gsplat JIT
conda deactivate && conda activate parttwin_sim # once, so this shell picks up the new hooks
# DEFAULT — ManiSkill GUI: simulation, physics, robot, the same env used for training
python -m parttwin1d.cli.gui --config configs/examples/hinged_box_panda.yaml

# Web splat viewer (viser, browser): just look at / render the Gaussians
python -m parttwin1d.cli.web --config configs/examples/hinged_box.yaml --port 8080
# open http://127.0.0.1:8080
```

| | `parttwin gui` (default) | `parttwin web` |
|---|---|---|
| for | everything: simulation, physics, robot, interaction, training env | visualizing the splats, simple rendering |
| window | ManiSkill's own viewer (desktop) | browser (works over SSH) |
| contents | Gaussians depth-composited with SAPIEN (robot, collision proxies) | Gaussians only; kinematic joint sliders, render modes, calibrated views, export |

## Training

The ManiSkill GUI runs `PArtTwin-v1`, registered with ManiSkill / gymnasium:

```python
import gymnasium as gym
import parttwin1d.envs  # registers PArtTwin-v1
env = gym.make("PArtTwin-v1", config_path="configs/examples/hinged_box_panda.yaml",
               num_envs=16, sim_backend="physx_cuda", obs_mode="state", render_mode=None)
```

Tested: 1 env on `physx_cpu`, 4 vectorized envs on `physx_cuda` (state obs `[N, 20]`,
`pd_joint_pos` actions `[N, 8]`). Reward/success are not defined yet (`reward_mode="none"`),
and no PPO is implemented.

Other commands (`parttwin <cmd>` is the same as `python -m parttwin1d.cli.<cmd>`):

```bash
python -m parttwin1d.cli.doctor --provenance --check-gsplat     # versions, import paths, SHAs, CUDA
python -m parttwin1d.cli.inspect --config configs/examples/hinged_box.yaml
python -m parttwin1d.cli.render --config configs/examples/hinged_box.yaml \
    --joint door_hinge --q-start 0 --q-end 1.3 --frames 20 --out outputs/hinged_box
python -m pytest -q                                              # unit tests (CPU)
PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/integration   # real PhysX + gsplat CUDA
PARTTWIN_RUN_GUI_TESTS=1 python -m pytest -v tests/gui           # real browser (system Chrome)
```

`make setup | doctor | test | test-gpu | gui | web | render | inspect | evidence` wrap the same.

## Layout

```
src/parttwin1d/   config/ assets/ geometry/ sim/ rendering/ viewer/ evaluation/ cli/
third_party/      ManiSkill @ v3.0.1, gsplat @ v1.5.3, nerfview @ 4538024 (git submodules)
configs/          examples/hinged_box.yaml, real_object.template.yaml, gui.defaults.yaml
examples/         hinged_box/ (tracked synthetic fixture), demo_articulated.py
tests/            unit/ (CPU), integration/ (real PhysX + CUDA), gui/ (real browser)
scripts/          bootstrap_submodules.sh, install_conda_hooks.sh, check_environment.sh, test*.sh, run_*gui.sh
env/conda/        activate.sh / deactivate.sh — conda hooks (CUDA_HOME, CPATH, arch list, PYTHONPATH)
docs/             architecture, installation, coordinate_frames, urdf_and_gaussians, gui, testing,
                  third_party, IMPLEMENTATION_REPORT
legacy/experiments/  archived smoke-era code (not importable, not collected)
```

## Using your own object

Copy `configs/real_object.template.yaml` next to your export, fill in the
**measured** URDF path, PLY paths, `T_world_root`, every `T_link_ply` and camera
calibration, then run `parttwin inspect` before the GUI. See
`docs/urdf_and_gaussians.md` and `docs/coordinate_frames.md`.

## Robot

Add a ManiSkill robot to the same PhysX scene with a `robot:` block (see
`configs/examples/hinged_box_panda.yaml`, Franka Panda):

```yaml
robot:
  uid: panda                 # any ManiSkill-registered agent; tested: panda
  T_world_base: [[0,-1,0,0.40],[1,0,0,-0.75],[0,0,1,0],[0,0,0,1]]   # explicit root pose
  control_mode: pd_joint_pos # absolute joint targets (interactive control)
  initial_qpos: rest         # agent keyframe or explicit list
```

The ManiSkill GUI shows it (SAPIEN meshes, depth-composited with the splats) with
per-joint sliders: kinematic mode teleports, dynamics mode sets PD targets the robot
tracks under physics — it can push the object (tested: door opened 0 → 0.93 rad by
contact). The web viewer ignores the `robot:` block (splats only).

### Real rig: Doosan M0609 + the dataset's cameras

`parttwin import-real` writes a config with the real acquisition setup of a dataset episode
(world = robot `base_link`): the **Doosan M0609** (official description, submodule
`third_party/doosan-robot2`) with the episode's calibrated tool (`pointed_tip`: TCP 0.1876174 m
along EE +Z), and the **real cameras** (`metadata/cameras.json`: exact rectified K, OpenCV c2w,
calibration status copied into the header). They are ManiSkill **sensor cameras**, so
`obs_mode="rgb+depth+segmentation"` renders from the real viewpoints, and the GUI's camera
panel snaps to them. The robot starts at the IK of the first recorded EE pose.

```bash
EP="/media/samuelemara/Extreme SSD/Samuele/Backup_09_10_26/Sapien/output/real/final_red_fridge_episode_000000"
parttwin import-real --episode "$EP" --out configs/real/final_rig_doosan.yaml   # (committed)
parttwin gui --config configs/real/final_rig_doosan.yaml
parttwin real-check --config configs/real/final_rig_doosan.yaml --episode "$EP" --out outputs/real_check
```

`real-check` replays the recorded EE poses (IK, FK-checked), renders the sim robot from the
real cameras and compares it with the **measured depth** on the robot pixels, plus two controls
(base shifted 3 cm, other wrist branch). Red fridge episode 0, 7 frames x 3 cameras: median
|d_real - d_sim| 2.0 cm, 87 % of pixels within 5 cm (control shift: 8.1 cm / 67 %; other
wrist: 9.2 cm / 56 %). The registration is `OPERATOR_APPLIED_ROBOT_REGISTRATION_UNVERIFIED`;
this check is evidence, not a calibration. Not modelled: the Inspire RH56 hand (unused in the
`final_*` recordings), the real force-sensor/adapter geometry (the tool is a thin cylinder of
the calibrated length). The object is a stand-in (hinged-box fixture placed on the fridge).

### Real red fridge + Doosan (estimated hinge physics)

`configs/real/red_fridge_doosan.yaml`: the RigEuler3DGS Phase-5 splats of the red fridge
(`.../ours_phase45_cautious_real_v2_sim_assets/red_fridge/final_red_fridge_episode_000000`)
with the real Doosan rig. That asset ships visuals + kinematics only (`BLOCKED_MISSING_PHYSICS`),
so `examples/real/red_fridge_ep0/make_model.py` writes `model.urdf` + `physics.yaml`: oriented
collision boxes fitted robustly to the splats (door slab, hollow cabinet with open front),
closed stop = the reconstruction's closed plateau (0.833 rad), and **estimated** door mass
(1 kg), hinge Coulomb friction (0.2 N·m, it must exceed the 0.10 N·m gravity torque about the
tilted axis because the real door stays put) and viscous damping (0.02 N·m·s/rad). URDF
`<dynamics friction>` is now simulated as Coulomb friction (force-limited velocity drive: sticks
below F, slides at F).

```bash
parttwin gui --config configs/real/red_fridge_doosan.yaml
```

Check: replaying the recorded robot motion (IK, 50 Hz PD tracking) under physics, the simulated
door follows the reconstructed door angle with mean error 0.014 rad (max 0.077 rad), closes at
the same time and stays shut while the robot retracts (`tests/integration/test_red_fridge.py`).

### Static room background (all real datasets)

`configs/real/backgrounds/static_bg_dual_cam0_cam2_20261123_153949.yaml` describes the empty-room
3DGS (`assets/real_objects/static_bg_dual_cam0_cam2_20261123_153949*`). Its capture names the
cameras differently from the robot rigs: **capture `cam_000` = rig `cam_001`, capture `cam_002` =
rig `cam_002`** (same physical cameras; real images coincide within 0-2 px across sessions).
The capture had refined cam_002 by 3.9 deg relative to cam_000, which the robot contradicts, so
`parttwin refit-background` re-calibrated the capture cameras onto the rig poses and re-fitted the
splats (cam_002 photometric L1 0.051 -> 0.0004). `parttwin import-real` now adds a `background:`
block to every real config (default spec above, `--background none` to skip), placed through the
mapped camera: identity for the 7 episodes of 2026-10-21, the operator base registration G for the
110 `final_*` episodes; `fridge_plastic_20261016` (cameras re-mounted) falls back to identity with a
warning. Toggle it in the GUI ("Show background") or the web viewer (Render panel).
Not covered: `cam_000`'s view of the room (never captured; renders as streaks).

With a real object standing directly on the table, pass `--ground-background` to
`import-real`. The fridge and robot stay fixed. The background is rotated and translated
so its fitted table plane coincides with the actual planar lower face of the static
collision floor. This replaces the earlier single-point vertical adjustment, which
could select four vertices from different faces of a tilted thin box.

Red fridge: floor centre Z **-64.275 mm**, fitted table before grounding **+13.822 mm**,
correction at that location **-78.097 mm** and background rotation **4.445 degrees**.
The fitted planes coincide algebraically over the whole floor; an independent background
refit gives **0.736 mm** height residual, **0.141 degrees** normal difference, and at most
**1.23 mm** corner-to-plane residual. The floor is collision geometry estimated from the
real object's reconstruction, not surveyed ground truth. All RGB-D/COLMAP camera
calibration, object geometry, robot poses and TCP transforms stay unchanged.

See [the grounding report](docs/red_fridge_background_grounding.md) and
`configs/real/red_fridge_background_grounding.json`. This is a simulator-only background
placement; it is not a correction to the acquisition calibration. Other scene configs
keep their existing background placements.

### All real objects (one object + background + robot)

`parttwin build-object` writes a URDF + `physics.yaml` for a RigEuler3DGS sim asset (kinematics
unchanged; body = hollow box from the object's own splat cluster, open on the side its part closes;
part = oriented box, carved so no recorded tool position is inside it, plus a contact pad where the
recorded tool tip pushed it; closed stop = observed end nearest the body; estimated mass / friction).
Scenes (`configs/real/<obj>_doosan.yaml`): `red_fridge`, `light_blue_box` (drawer), `matchbox`,
`orange_suitecase` (handle), `black_box` (lid). Replaying the recorded robot motion, the part follows
the reconstruction: mean error fridge 0.014 rad, drawer 0.010 m, matchbox 0.024 rad, suitcase 0.020 rad.
Black box: its reconstructed hinge does not match the tool path (tip drifts 59 mm in the lid frame), so
no contact pad and the replay does not open the lid. The box, matchbox and suitcase stand on cardboard
pedestals that are in neither reconstruction (they float; the background is not grounded for them).

Scope today: one articulated object + optional ManiSkill robot; no background Gaussians, no PPO.
Gsplat images/exports contain the object only (robot state is in the metadata).
