# URDF + per-link Gaussian PLYs

## Inputs

* **URDF** (metres, radians): one root link, fixed and movable joints with
  `<limit lower upper>` for revolute/prismatic, collision geometry and
  `<inertial>` where known. Loaded by **ManiSkill's URDF loader** into one PhysX
  articulation; URDF `<visual>` records are dropped (appearance = Gaussians).
* **One Graphdeco 3DGS PLY per rendered link** (`x y z opacity f_dc_0..2
  f_rest_* scale_0..2 rot_0..3`, `f_rest` channel-major). Degree 0–3 supported
  per link (mixed degrees are zero-padded). All Gaussians are kept.
  Plain XYZ/RGB point clouds are rejected.
* **`T_link_ply`** per link (required) — see `coordinate_frames.md`.

## Config (`schema_version: 1`)

See `configs/examples/hinged_box.yaml` (synthetic fixture) and
`configs/real_object.template.yaml` (placeholders only). Required:
`schema_version, object_name, urdf, T_world_root, links.<link>.{ply,T_link_ply}`.
Optional: `fixed_base` (default true), `initial_q`, `cameras[]`, `render`,
`viewer`, `sim`. Unknown keys are errors; relative paths resolve against the
config file.

## Joint semantics

* Active DoF are discovered **by name** from `Articulation.get_active_joints()`
  and `get_qlimits()` (PhysX order), cross-checked against the URDF; fixed and
  mimic joints are not DoF.
* `initial_q` defaults to 0 clipped into the limits.
* **Kinematic preview** sets q (and zero qvel) — no time passes.
* **Dynamics preview** steps PhysX (`env.step(None)`) under an explicit input:
  * **free joint** (default; optional generalized force/torque): drive stiffness 0,
    damping = URDF `<dynamics damping>` → `I(q)·q̈ = τ − c·q̇` (+ gravity, contacts,
    joint limits). Verified against the closed form (0.17 % of displacement).
  * **PD target**: PhysX implicit drive, stiffness `sim.drive_stiffness`, damping
    URDF + `sim.drive_damping`, force limit `sim.drive_force_limit`; targets clamped
    into the URDF limits (reported). Verified against the ODE (max 0.2 mrad).
  * Not modelled: URDF Coulomb `<dynamics friction>` (SAPIEN 3.0.3 never applies it;
    PhysX's joint *friction coefficient* is a different, dimensionless quantity).
    PhysX extras are explicit config: `sim.joint_friction`, `sim.link_linear_damping`,
    `sim.link_angular_damping` (default 0; PhysX would silently use 0.05).

## Checking a real export

```bash
python -m parttwin1d.cli.inspect --config assets/<obj>/object.yaml
```

Field-by-field report: URDF joints (type, axis, limits, damping/friction),
links without collision/inertial data, PLY Gaussian counts / SH degree / AABB,
implausible extents (unit errors), **percentage of Gaussian means inside each
link's collision primitives** (frame/scale check), `initial_q` limits, camera
intrinsics and whether the object projects into each camera.
