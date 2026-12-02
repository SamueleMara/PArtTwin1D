#!/usr/bin/env python3
"""Simulation model of the red fridge from its ESTIMATED joint-dynamics asset (forceartgs g9, v000).

Input (read-only): <asset>/model.urdf + <asset>/gaussians/{static,moving}_canonical.ply, and the extended joint
states of the episode (joint_states.npz). The asset has the identified joint dynamics only (inertia about the
axis M, damping c, Coulomb friction Td) and no collision / stops / static inertial. This script keeps the
identified kinematics and dynamics and adds what a robot needs to push the door:

* joint frame +Z = the hinge axis (the asset's moving-link frame is the hinge point with world axes; rotating it
  about the hinge point keeps q, the axis and the moving-part inertia about the axis M unchanged);
* stops: closed = the median of the closed plateau of the extended joint states (last quarter), open = closed
  + OPENING (typical mini-fridge stop; the recording only shows the door between ~38 deg open and shut);
* collision: one OBB per part from the splats: the door slab (PCA of its opaque Gaussians in the hinge plane)
  and the fridge body (z = hinge axis, minimal-area footprint);
* a static inertial (fixed base: no dynamic effect).

Outputs next to this script: model.urdf (visuals -> visual/*.ply, copied), physics.yaml (every number + its
source), joint_trajectory.csv. `parttwin export-object --config configs/real/red_fridge_estimated_doosan.yaml`
then writes model.usd + object.yaml.

    python examples/real/red_fridge_estimated/make_model.py [--asset DIR] [--joint-states NPZ]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ASSET = REPO / "assets/real_objects/final_red_fridge_episode_000000/v000"
JOINT_STATES = Path("/media/samuelemara/Extreme SSD/Samuele/results_29_11_26/joint_states_extended/"
                    "final_red_fridge_episode_000000/authority_v000/joint_states.npz")

# ----------------------------------------------------------------- estimates (not identified)
OPENING = np.radians(110.0)  # rad from closed: typical mini-fridge door stop (100-120 deg)
BODY_MASS = 9.0              # kg: fixed base, no dynamic effect
OPAQUE = 0.5                 # Gaussians with opacity above this define the geometry
BODY_RADIUS = 0.30           # m: static Gaussians this close (horizontally) to the body median form the body OBB
DOOR_SECTOR = np.radians(30.0)  # door Gaussians: within this angle (about the axis) of the densest direction
EFFORT, VELOCITY = 20.0, 5.0  # URDF <limit> attributes (not used by the twin)


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def T_of(origin) -> np.ndarray:
    T = np.eye(4)
    if origin is not None:
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
        T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return T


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
    return Rotation.from_matrix(R).as_euler("xyz")  # URDF rpy = fixed-axis X, Y, Z


def obb_yaw(p, steps=180):
    """Box about z: the yaw with the smallest p1-p99 footprint; returns (yaw, lo, hi) in the yawed frame."""
    best = None
    for yaw in np.linspace(0.0, np.pi / 2, steps, endpoint=False):
        x = p @ Rz(yaw)
        lo, hi = np.percentile(x, 1, axis=0), np.percentile(x, 99, axis=0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, yaw, lo, hi)
    return best[1:]


def door_slab(xl):
    """Door slab in the link frame (z = hinge axis): centre, R (cols: d x z, width d -> free end, z), size."""
    def pca(p):
        c = p[:, :2] - p[:, :2].mean(0)
        _, V = np.linalg.eigh(c.T @ c)
        d = np.r_[V[:, 1], 0.0]
        d *= np.sign(np.median(p @ d))            # width direction: hinge -> free end
        return d, np.cross(d, [0.0, 0.0, 1.0])
    # the door is the dense strip leaving the axis at one angle; the moving splats also hold a cluster of
    # strays inside the cabinet (other angles): keep the strip (+-DOOR_SECTOR around the histogram peak)
    ang = np.arctan2(xl[:, 1], xl[:, 0])
    h, e = np.histogram(ang, bins=72, range=(-np.pi, np.pi))
    peak = 0.5 * (e[h.argmax()] + e[h.argmax() + 1])
    sector = np.abs((ang - peak + np.pi) % (2 * np.pi) - np.pi) < DOOR_SECTOR
    d, n = pca(xl[sector])
    pn = xl @ n
    keep = sector & (np.abs(pn - np.median(pn[sector])) < 0.04)
    d, n = pca(xl[keep])
    p = xl[keep]
    lo = np.array([np.percentile(p @ n, 2), np.percentile(p @ d, 1), np.percentile(p[:, 2], 1)])
    hi = np.array([np.percentile(p @ n, 98), np.percentile(p @ d, 99), np.percentile(p[:, 2], 99)])
    R = np.column_stack([n, d, [0.0, 0.0, 1.0]])
    return R @ (0.5 * (lo + hi)), R, hi - lo, {"kept": int(keep.sum()), "of": int(len(keep))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--asset", type=Path, default=ASSET)
    ap.add_argument("--joint-states", type=Path, default=JOINT_STATES)
    a = ap.parse_args(argv)
    src = ET.parse(a.asset / "model.urdf").getroot()
    est = json.loads((a.asset / "STATUS.json").read_text())["estimate"]
    j = src.find("joint")
    if j.get("type") not in ("continuous", "revolute") or est["joint_type"] != "revolute":
        raise ValueError("expected the asset's revolute (continuous) joint")
    if np.abs(T_of(j.find("origin"))[:3, :3] - np.eye(3)).max() > 1e-12:
        raise ValueError("expected the asset's joint frame to have world axes")
    hinge = T_of(j.find("origin"))[:3, 3]
    axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
    axis /= np.linalg.norm(axis)
    link = {lk.get("name"): lk for lk in src.findall("link")}
    T_W_Ps = T_of(link["static_link"].find("visual/origin"))                       # static_link = world
    T_W_Pm = T_of(j.find("origin")) @ T_of(link["moving_link"].find("visual/origin"))  # at q = 0
    ine = link["moving_link"].find("inertial")
    if np.abs(T_of(ine.find("origin")) - np.eye(4)).max() > 1e-12:
        raise ValueError("expected the moving inertial at the link origin (COM on the axis)")
    m_door = float(ine.find("mass").get("value"))
    ie = ine.find("inertia").attrib
    I_old = np.array([[float(ie["ixx"]), float(ie["ixy"]), float(ie["ixz"])],
                      [float(ie["ixy"]), float(ie["iyy"]), float(ie["iyz"])],
                      [float(ie["ixz"]), float(ie["iyz"]), float(ie["izz"])]])
    c = float(j.find("dynamics").get("damping"))
    Td = float(j.find("dynamics").get("friction"))

    # joint frame: z = axis, x = world x projected off the axis
    x = np.array([1.0, 0.0, 0.0]) - axis[0] * axis
    x /= np.linalg.norm(x)
    R_j = np.column_stack([x, np.cross(axis, x), axis])
    T_j = np.eye(4)
    T_j[:3, :3], T_j[:3, 3] = R_j, hinge
    T_link_Pm = np.linalg.inv(T_j) @ T_W_Pm
    I_new = R_j.T @ I_old @ R_j
    if abs(I_new[2, 2] - est["M"]) > 1e-6 * est["M"]:
        raise ValueError(f"inertia about the axis {I_new[2, 2]} != identified M {est['M']}")

    # stops from the extended joint states
    z = np.load(a.joint_states)
    t, q, ok = z["timestamp_s"], z["q"], z["q_valid"].astype(bool)
    plateau = q[ok & (t >= t.min() + 0.75 * (t.max() - t.min()))]
    if plateau.std() > 0.01:
        raise ValueError(f"no closed plateau at the end of the joint states (std {plateau.std():.4f} rad)")
    q_closed = float(np.median(plateau))
    opens = np.sign(q[ok][0] - q_closed)           # the recording starts open
    lower, upper = sorted([q_closed, q_closed + opens * OPENING])

    # door slab in the new moving-link frame
    xm = opaque_means(a.asset / "gaussians/moving_canonical.ply")
    xl = xm @ T_link_Pm[:3, :3].T + T_link_Pm[:3, 3]
    d_c, d_R, d_size, d_rep = door_slab(xl)

    # fridge body: one OBB (z = hinge axis, in-plane yaw of the minimal p1-p99 footprint) of the opaque static
    # Gaussians near the body (the static splats also hold bits of the room wall / table)
    xs = opaque_means(a.asset / "gaussians/static_canonical.ply")
    xs = xs @ T_W_Ps[:3, :3].T + T_W_Ps[:3, 3]
    xj = (xs - hinge) @ R_j                         # joint frame at q = 0 (z = axis)
    z_lo, z_hi = d_c[2] - d_size[2] / 2, d_c[2] + d_size[2] / 2
    near = (xj[:, 2] > z_lo - 0.05) & (xj[:, 2] < z_hi + 0.05)
    near &= np.linalg.norm(xj[:, :2] - np.median(xj[near, :2], 0), axis=1) < BODY_RADIUS
    b_yaw, b_lo, b_hi = obb_yaw(xj[near])
    R_b = R_j @ Rz(b_yaw)
    b_size = b_hi - b_lo
    b_c = hinge + R_b @ (0.5 * (b_lo + b_hi))
    I_body = box_inertia(BODY_MASS, b_size, R_b)

    # self-contained folder: visuals next to the URDF
    (HERE / "visual").mkdir(exist_ok=True)
    for part, dst in (("static", "visual/static.ply"), ("moving", "visual/moving.ply")):
        s = a.asset / f"gaussians/{part}_canonical.ply"
        if not (HERE / dst).is_file() or sha256(HERE / dst) != sha256(s):
            shutil.copy2(s, HERE / dst)
    with open(HERE / "joint_trajectory.csv", "w") as f:
        f.write("source_frame,rgbd_frame,timestamp_s,q,sigma_q,valid\n")
        for row in zip(z["source_frame_index"], z["rgbd_frame_index"], t, q, z["q_sigma"], ok):
            f.write("%d,%d,%.6f,%.9g,%.6g,%d\n" % row)

    Ib, In = I_body, I_new
    urdf = f"""<?xml version="1.0"?>
<!-- GENERATED by examples/real/red_fridge_estimated/make_model.py - edit the script, not this file.
     Red fridge (final_red_fridge_episode_000000), forceartgs g9 estimated asset v000. Joint axis, hinge point,
     q and the identified dynamics (M about the axis, damping c, Coulomb friction Td) are the asset's; the joint
     frame is rotated so +Z is the axis. Added (estimates, see physics.yaml): collision boxes, joint stops, static
     inertial. Visuals = 3DGS PLYs (not triangle meshes). -->
<robot name="red_fridge_estimated_v000">
  <link name="static_link">
    <visual name="static_3dgs"><origin xyz="{fmt(T_W_Ps[:3, 3])}" rpy="{fmt(rpy(T_W_Ps[:3, :3]))}"/><geometry><mesh filename="visual/static.ply"/></geometry></visual>
    <inertial><origin xyz="{fmt(b_c)}"/><mass value="{BODY_MASS}"/>
      <inertia ixx="{Ib[0, 0]:.6g}" iyy="{Ib[1, 1]:.6g}" izz="{Ib[2, 2]:.6g}" ixy="{Ib[0, 1]:.6g}" ixz="{Ib[0, 2]:.6g}" iyz="{Ib[1, 2]:.6g}"/></inertial>
    <collision name="body"><origin xyz="{fmt(b_c)}" rpy="{fmt(rpy(R_b))}"/><geometry><box size="{fmt(b_size)}"/></geometry></collision>
  </link>
  <link name="moving_link">
    <visual name="moving_3dgs"><origin xyz="{fmt(T_link_Pm[:3, 3])}" rpy="{fmt(rpy(T_link_Pm[:3, :3]))}"/><geometry><mesh filename="visual/moving.ply"/></geometry></visual>
    <inertial><origin xyz="0 0 0"/><mass value="{m_door:.9g}"/>
      <inertia ixx="{In[0, 0]:.12g}" iyy="{In[1, 1]:.12g}" izz="{In[2, 2]:.12g}" ixy="{In[0, 1]:.12g}" ixz="{In[0, 2]:.12g}" iyz="{In[1, 2]:.12g}"/></inertial>
    <collision name="door"><origin xyz="{fmt(d_c)}" rpy="{fmt(rpy(d_R))}"/><geometry><box size="{fmt(d_size)}"/></geometry></collision>
  </link>
  <joint name="{j.get('name')}" type="revolute">
    <parent link="static_link"/><child link="moving_link"/>
    <origin xyz="{fmt(hinge)}" rpy="{fmt(rpy(R_j))}"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lower:.6f}" upper="{upper:.6f}" effort="{EFFORT}" velocity="{VELOCITY}"/>
    <dynamics damping="{c:.9g}" friction="{Td:.9g}"/>
  </joint>
</robot>
"""
    (HERE / "model.urdf").write_text(urdf)
    T_lp = {"static_link": T_W_Ps, "moving_link": T_link_Pm}
    prov = {
        "asset": str(a.asset.resolve()),
        "hashes": {"model.urdf": sha256(a.asset / "model.urdf"),
                   "STATUS.json": sha256(a.asset / "STATUS.json"),
                   "joint_states.npz": sha256(a.joint_states),
                   "visual/static.ply": sha256(HERE / "visual/static.ply"),
                   "visual/moving.ply": sha256(HERE / "visual/moving.ply")},
        "joint_states": str(a.joint_states),
        "frames": {"world": "robot base_link = capture world Wc = static_link; T_world_root = identity",
                   "joint": "asset hinge point and axis; joint frame rotated so +Z = axis (x = world x off the axis)",
                   "T_link_ply": {k: v.tolist() for k, v in T_lp.items()}},
        "identified": {"source": "STATUS.json estimate + model.urdf (forceartgs g9), unchanged",
                       "moving_axis_inertia_kg_m2": est["M"], "damping_Nms_rad": c, "coulomb_friction_Nm": Td,
                       "moving_mass_kg": {"value": m_door, "basis": "asset placeholder: COM on the axis, so the mass "
                                          "has no effect on the joint or its gravity torque"},
                       "method": est["method"], "rmse_over_sigma": est.get("physx_rmse_over_sigma")},
        "assumptions": {
            "closed_stop_rad": {"value": q_closed, "basis": "median of the closed plateau (last quarter of the "
                                f"extended joint states, std {plateau.std():.4f} rad)"},
            "open_stop_rad": {"value": float(upper if opens > 0 else lower),
                              "basis": f"{np.degrees(OPENING):.0f} deg from closed (typical mini-fridge stop)"},
            "body_mass_kg": {"value": BODY_MASS, "basis": "estimate; fixed base, no dynamic effect"},
            "collision": {
                "door": {"centre_link": d_c.tolist(), "size_normal_width_height": d_size.tolist(), **d_rep,
                         "basis": "PCA slab of the opaque door Gaussians; thickness p2-p98, width/height p1-p99"},
                "body": {"centre_world": b_c.tolist(), "size": b_size.tolist(), "points": int(near.sum()),
                         "basis": "one OBB: z = hinge axis, yaw of the minimal-area p1-p99 footprint of the opaque "
                                  f"static Gaussians within {BODY_RADIUS} m of the body and the door height"},
                "note": "one solid OBB per part; the closed door overlaps the body box (parent/child links of an "
                        "articulation do not collide)"},
            "not_modelled": ["magnetic gasket closing force", "door seal compliance", "table / floor",
                             "contact material: ManiSkill default (friction 0.3, restitution 0)"],
        },
    }
    prov = json.loads(json.dumps(prov, default=float))
    (HERE / "physics.yaml").write_text("# GENERATED by make_model.py\n" + yaml.safe_dump(prov, sort_keys=False))
    print(f"wrote {HERE / 'model.urdf'}: stops [{lower:.4f}, {upper:.4f}] rad (closed {q_closed:.4f}); door slab "
          f"{np.round(d_size, 3).tolist()} m ({d_rep['kept']}/{d_rep['of']} Gaussians); body OBB "
          f"{np.round(b_size, 3).tolist()} m from {int(near.sum())} Gaussians; M {I_new[2, 2]:.4f} kg m^2, "
          f"c {c:.4g}, Td {Td:.4g}")
    print("moving_link T_link_ply:\n" + "\n".join(f"  - [{', '.join(repr(round(float(v), 12)) for v in r)}]"
                                                   for r in T_link_Pm))


if __name__ == "__main__":
    main()
