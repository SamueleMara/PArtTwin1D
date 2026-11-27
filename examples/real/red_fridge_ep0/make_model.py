#!/usr/bin/env python3
"""Build the simulation model of the real red fridge (final_red_fridge_episode_000000).

Inputs (read-only): the RigEuler3DGS Phase-5 sim asset (visual + kinematics; status
BLOCKED_MISSING_PHYSICS, no URDF):
    <asset>/asset.yaml, <asset>/visual/{static,moving}.ply, <asset>/joint_trajectory.csv
Outputs (next to this script): model.urdf, physics.yaml (every number + its provenance).

Frames: the asset's capture world Wc is the robot base_link frame (the Phase-5 model was
trained on the rig cameras, whose poses are in base_link; the splats overlay the real
images from all 3 cameras). static_link = Wc, so in the twin config T_world_root =
identity and world = base_link. Kinematics (hinge pose, axis, q convention) are copied
from asset.yaml unchanged: q = 0 is the anchor (door open, RGB-D frame 100), q grows as
the door closes; joint_trajectory.csv `original_frame` = RGB-D output frame (25 Hz).

Geometry comes from the splats, robustly: static.ply also contains the room's corner wall
and the door Gaussians include a few strays inside the cabinet, so plain bounding boxes
are wrong (they jammed the tool in the door). The door is an oriented slab (PCA of its
Gaussians in the hinge plane); the cabinet is a hollow oriented box aligned with the
closed door, with an open front so the closed door seals it and the tool can enter.

Physics is NOT measured. Values are engineering estimates for a ~25 L retro mini fridge,
each with its reason; physics.yaml lists them under `assumptions`.

    python examples/real/red_fridge_ep0/make_model.py [--asset DIR]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ASSET = Path("/media/samuelemara/Extreme SSD/Samuele/results_11_10_26/ours_phase45_cautious_real_v2_sim_assets/"
             "red_fridge/final_red_fridge_episode_000000")

# ----------------------------------------------------------------- estimates (not measured)
DOOR_MASS = 1.0            # kg: plastic shell + PU foam + magnetic gasket + liner of a ~25 L mini fridge door
BODY_MASS = 9.0            # kg: fixed base, does not enter the dynamics
MAX_OPENING = np.radians(110.0)  # rad from closed: typical mini-fridge door stop (100-120 deg)
HINGE_FRICTION = 0.20      # N·m Coulomb: the door stays where the robot leaves it (trajectory plateau), so the
                           # hinge friction exceeds the gravity torque about the tilted axis (computed below)
HINGE_DAMPING = 0.02       # N·m·s/rad viscous (plastic pin hinge; small next to the friction)
VELOCITY_LIMIT = 5.0       # rad/s
EFFORT = 20.0              # N·m (only used by the optional PD drive)
WALL = 0.02                # m: cabinet collision wall thickness
OPAQUE = 0.5               # Gaussians with opacity above this define the geometry
MAX_CABINET_DEPTH = 0.40   # m behind the closed door: excludes the room wall (at 0.44-0.50 m)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def opaque_means(ply: Path) -> np.ndarray:
    from parttwin1d.assets.gaussian_ply import load_gaussian_ply

    g = load_gaussian_ply(ply)
    return np.asarray(g.means, np.float64)[np.asarray(g.opacities, np.float64).reshape(-1) > OPAQUE]


def Rz(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def box_inertia(m, size, R=np.eye(3)):
    x, y, z = size
    return R @ np.diag(m / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])) @ R.T


def fmt(v):
    return " ".join(f"{float(x):.9g}" for x in v)


def rpy(R):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_euler("xyz")  # URDF rpy = fixed-axis X, Y, Z


def door_slab(xl):
    """Oriented slab of the door in its link frame: (centre, R (cols: normal, width, z), size)."""
    def pca(p):
        c = p[:, :2] - p[:, :2].mean(0)
        _, V = np.linalg.eigh(c.T @ c)
        d = V[:, 1] * np.sign(V[1, 1])  # width direction, pointing to the free end (+link y)
        return d, np.array([d[1], -d[0]])
    d, n = pca(xl)
    pn = xl[:, :2] @ n
    keep = np.abs(pn - np.median(pn)) < 0.06  # drop the stray cluster inside the cabinet
    d, n = pca(xl[keep])
    p = xl[keep]
    pw, pn, pz = p[:, :2] @ d, p[:, :2] @ n, p[:, 2]
    lo = np.array([np.percentile(pn, 2), np.percentile(pw, 1), np.percentile(pz, 1)])
    hi = np.array([np.percentile(pn, 98), np.percentile(pw, 99), np.percentile(pz, 99)])
    R = np.column_stack([[n[0], n[1], 0.0], [d[0], d[1], 0.0], [0.0, 0.0, 1.0]])
    centre_local = 0.5 * (lo + hi)
    return R @ centre_local, R, hi - lo, {"kept": int(keep.sum()), "of": int(len(keep)),
                                          "width_dir_angle_from_link_y_deg": float(np.degrees(np.arctan2(-d[0], d[1])))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--asset", type=Path, default=ASSET)
    a = ap.parse_args(argv)
    spec = yaml.safe_load((a.asset / "asset.yaml").read_text())
    jt = spec["joint"]
    T_pj = np.array(jt["T_parent_joint"], np.float64)
    T_lp = np.array(spec["links"]["moving_link"]["T_link_ply"], np.float64)
    if np.abs(T_lp @ T_pj - np.eye(4)).max() > 1e-9:
        raise ValueError("asset: moving T_link_ply != inv(T_parent_joint)")

    # closed stop: the reconstruction's plateau after the push (last quarter of the trajectory)
    rows = list(csv.DictReader(open(a.asset / jt["trajectory"])))
    fr = np.array([int(r["original_frame"]) for r in rows])
    q = np.array([float(r["q"]) for r in rows])
    plateau = q[fr >= fr.min() + 0.75 * (fr.max() - fr.min())]
    if plateau.std() > 0.01:
        raise ValueError(f"trajectory has no closed plateau (std {plateau.std():.4f} rad)")
    q_closed = float(np.median(plateau))
    lower = q_closed - MAX_OPENING

    # door: oriented slab in the link frame (J0: +Z = hinge axis)
    xl = opaque_means(a.asset / "visual" / "moving.ply") @ T_lp[:3, :3].T + T_lp[:3, 3]
    d_c, d_R, d_size, d_rep = door_slab(xl)
    I_door = box_inertia(DOOR_MASS, d_size, d_R)
    I_axis = I_door[2, 2] + DOOR_MASS * (d_c[0] ** 2 + d_c[1] ** 2)

    # cabinet: hollow box aligned with the closed door (world = static_link frame)
    R_closed = T_pj[:3, :3] @ Rz(q_closed) @ d_R  # cols: door outward normal, width, axis
    n_w, u_w = R_closed[:, 0], R_closed[:, 1]
    depth_w = -n_w                                  # into the cabinet
    z_w = np.cross(u_w, depth_w)
    R_cab = np.column_stack([u_w, depth_w, z_w])    # right-handed: width, depth, up (along the hinge axis)
    hinge = T_pj[:3, 3]
    front = -(d_c @ d_R[:, 0] - d_size[0] / 2)      # door inner face, as depth behind the hinge line
    xs = opaque_means(a.asset / "visual" / "static.ply")
    rel = (xs - hinge) @ R_cab                      # (width, depth, up) coordinates
    w_door = d_size[1]
    inside = (rel[:, 1] > front) & (rel[:, 1] < MAX_CABINET_DEPTH) & (rel[:, 0] > -0.12) & (rel[:, 0] < w_door + 0.08)
    c_lo = np.array([np.percentile(rel[inside, 0], 1), front, np.percentile(rel[inside, 2], 1)])
    c_hi = np.array([np.percentile(rel[inside, 0], 99), np.percentile(rel[inside, 1], 99),
                     np.percentile(rel[inside, 2], 99)])
    c_size, c_mid = c_hi - c_lo, 0.5 * (c_lo + c_hi)

    def cab(local_centre, size):
        return hinge + R_cab @ np.asarray(local_centre), size

    walls = {
        "back": cab([c_mid[0], c_hi[1] - WALL / 2, c_mid[2]], [c_size[0], WALL, c_size[2]]),
        "hinge_side": cab([c_lo[0] + WALL / 2, c_mid[1], c_mid[2]], [WALL, c_size[1], c_size[2]]),
        "free_side": cab([c_hi[0] - WALL / 2, c_mid[1], c_mid[2]], [WALL, c_size[1], c_size[2]]),
        "bottom": cab([c_mid[0], c_mid[1], c_lo[2] + WALL / 2], [c_size[0], c_size[1], WALL]),
        "top": cab([c_mid[0], c_mid[1], c_hi[2] - WALL / 2], [c_size[0], c_size[1], WALL]),
    }
    if z_w[2] < 0:  # the asset's hinge axis points down, so the cabinet's 3rd axis does too: name walls by world height
        walls["bottom"], walls["top"] = walls["top"], walls["bottom"]
    I_body = box_inertia(BODY_MASS, c_size, R_cab)
    body_com = hinge + R_cab @ c_mid

    # gravity torque about the (tilted) hinge axis over the joint range
    axis_w = T_pj[:3, :3] @ np.array([0.0, 0.0, 1.0])
    tau_g = np.array([float(np.cross(T_pj[:3, :3] @ Rz(qq) @ d_c, DOOR_MASS * np.array([0, 0, -9.81])) @ axis_w)
                      for qq in np.linspace(lower, q_closed, 200)])
    if np.abs(tau_g).max() >= HINGE_FRICTION:
        raise ValueError(f"hinge friction {HINGE_FRICTION} does not hold the door against gravity "
                         f"({np.abs(tau_g).max():.3f} N·m) although the real door stays put")

    cab_rpy = rpy(R_cab)
    coll = "\n".join(f'    <collision name="wall_{n}"><origin xyz="{fmt(c)}" rpy="{fmt(cab_rpy)}"/>'
                     f'<geometry><box size="{fmt(sz)}"/></geometry></collision>' for n, (c, sz) in walls.items())
    I_b, I_d = I_body, I_door
    urdf = f"""<?xml version="1.0"?>
<!-- GENERATED by examples/real/red_fridge_ep0/make_model.py - edit the script, not this file.
     Real red fridge (final_red_fridge_episode_000000). Kinematics: RigEuler3DGS Phase-5 asset (asset.yaml).
     Inertia / collision / joint stops / friction: ESTIMATES, not measurements - see physics.yaml. -->
<robot name="red_fridge_ep0">
  <link name="static_link">
    <inertial><origin xyz="{fmt(body_com)}"/><mass value="{BODY_MASS}"/>
      <inertia ixx="{I_b[0, 0]:.6g}" iyy="{I_b[1, 1]:.6g}" izz="{I_b[2, 2]:.6g}" ixy="{I_b[0, 1]:.6g}" ixz="{I_b[0, 2]:.6g}" iyz="{I_b[1, 2]:.6g}"/></inertial>
{coll}
  </link>
  <link name="moving_link">
    <inertial><origin xyz="{fmt(d_c)}"/><mass value="{DOOR_MASS}"/>
      <inertia ixx="{I_d[0, 0]:.6g}" iyy="{I_d[1, 1]:.6g}" izz="{I_d[2, 2]:.6g}" ixy="{I_d[0, 1]:.6g}" ixz="{I_d[0, 2]:.6g}" iyz="{I_d[1, 2]:.6g}"/></inertial>
    <collision name="door"><origin xyz="{fmt(d_c)}" rpy="{fmt(rpy(d_R))}"/><geometry><box size="{fmt(d_size)}"/></geometry></collision>
  </link>
  <joint name="{jt['name']}" type="revolute">
    <parent link="static_link"/><child link="moving_link"/>
    <origin xyz="{fmt(T_pj[:3, 3])}" rpy="{fmt(rpy(T_pj[:3, :3]))}"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lower:.6f}" upper="{q_closed:.6f}" effort="{EFFORT}" velocity="{VELOCITY_LIMIT}"/>
    <dynamics damping="{HINGE_DAMPING}" friction="{HINGE_FRICTION}"/>
  </joint>
</robot>
"""
    (HERE / "model.urdf").write_text(urdf)
    prov = {
        "asset": str(a.asset),
        "asset_status": spec["status"],
        "hashes": {"asset.yaml": sha256(a.asset / "asset.yaml"),
                   "joint_trajectory.csv": sha256(a.asset / jt["trajectory"]),
                   "visual/static.ply": spec["links"]["static_link"]["ply_sha256"],
                   "visual/moving.ply": spec["links"]["moving_link"]["ply_sha256"]},
        "frames": {
            "world": "robot base_link = asset capture world Wc (static_link), T_world_root = identity",
            "evidence": "static splats overlap the fridge's object-mask depth back-projected from the 3 calibrated "
                        "cameras; renders from cam_000..002 overlay the real RGB at RGB-D frames 50 (open) and 144",
            "gravity": "base_link -z (robot base assumed level); hinge axis tilt from vertical: "
                       f"{np.degrees(np.arccos(abs(axis_w[2]))):.2f} deg (asset kinematics, not corrected)",
            "trajectory_index": "joint_trajectory.csv original_frame = RGB-D output frame (25 Hz) = robot sample / 2",
        },
        "kinematics": {"source": "asset.yaml joint (unchanged)", "q_units": "rad",
                       "q0": "door open (anchor, RGB-D frame 100)", "positive_q": "closing"},
        "assumptions": {
            "door_mass_kg": {"value": DOOR_MASS, "basis": "estimate: shell + foam + gasket + liner, ~25 L mini fridge"},
            "door_inertia_link_frame": {"value": I_door.tolist(), "basis": "uniform oriented slab over the door "
                                        "Gaussians", "about_hinge_kg_m2": I_axis},
            "body_mass_kg": {"value": BODY_MASS, "basis": "estimate; fixed base, no dynamic effect"},
            "closed_stop_rad": {"value": q_closed, "basis": "median of the reconstruction's closed plateau (last "
                                f"quarter of joint_trajectory.csv, std {plateau.std():.4f} rad); the real door stays "
                                "shut there while the robot retracts"},
            "open_stop_rad": {"value": float(lower), "basis": "110 deg from closed (typical mini-fridge stop)"},
            "hinge_coulomb_friction_Nm": {"value": HINGE_FRICTION, "basis": "the door holds its angle when released "
                                          "=> friction > max gravity torque about the tilted axis "
                                          f"({np.abs(tau_g).max():.3f} N·m over the range)"},
            "hinge_viscous_damping_Nms": {"value": HINGE_DAMPING, "basis": "estimate, plastic pin hinge"},
            "velocity_limit_rad_s": VELOCITY_LIMIT, "effort_Nm": EFFORT,
            "collision": {
                "door": {"centre_link": d_c.tolist(), "size_normal_width_height": d_size.tolist(), **d_rep,
                         "basis": "PCA slab of the door Gaussians; thickness p2-p98, width/height p1-p99"},
                "cabinet": {"frame": "aligned with the closed door (width, depth, up)", "size": c_size.tolist(),
                            "front_depth_m": float(front), "wall_m": WALL, "open_face": "front (sealed by the door)",
                            "basis": f"p1-p99 of static Gaussians behind the closed door, depth < {MAX_CABINET_DEPTH} "
                                     "m (excludes the room wall)"}},
            "not_modelled": ["magnetic gasket closing force near the closed stop", "door seal compliance",
                             "table / floor (both the fridge and the robot are fixed bases)",
                             "contact material: ManiSkill default (static/dynamic friction 0.3, restitution 0)"],
        },
        "gravity_torque_Nm": {"min": float(tau_g.min()), "max": float(tau_g.max())},
    }
    prov = json.loads(json.dumps(prov, default=float))  # numpy scalars -> plain floats
    (HERE / "physics.yaml").write_text("# GENERATED by make_model.py\n" + yaml.safe_dump(prov, sort_keys=False))
    print(f"wrote {HERE / 'model.urdf'}: door {DOOR_MASS} kg slab {np.round(d_size, 3).tolist()} m "
          f"(tilted {d_rep['width_dir_angle_from_link_y_deg']:.1f} deg in link), I_hinge {I_axis:.4f} kg m^2; "
          f"cabinet {np.round(c_size, 3).tolist()} m; limits [{lower:.3f}, {q_closed:.3f}] rad; friction "
          f"{HINGE_FRICTION} N·m vs gravity torque [{tau_g.min():.3f}, {tau_g.max():.3f}] N·m")


if __name__ == "__main__":
    main()
