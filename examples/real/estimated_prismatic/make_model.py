#!/usr/bin/env python3
"""Simulation models of the real objects whose ForceArtGS working joint is a SLIDE (prismatic).

    python examples/real/estimated_prismatic/make_model.py black_box orange_suitecase robot_dog

Writes examples/real/<object>_estimated/ for each object: model.urdf, physics.yaml (every number with its
source), joint_trajectory.csv, visual/{static,moving}.ply (copied). Then
`parttwin export-object --config configs/real/<object>_estimated_doosan.yaml` adds model.usd + object.yaml.

Sources (read-only):
* "asset"   forceartgs g9 estimated asset <asset>/v000: model.urdf (axis, T_W_P, identified M / c / Td along the
            axis), STATUS.json estimate, gaussians/*_canonical.ply, plus the extended joint states (joint_states.npz).
            The identified law has gravity zero: the scene configs set sim.object_gravity false.
* "handoff" ForceArtGS handoff only (no identified dynamics: the rest start is not covered): handoff json (axis,
            T_W_P), *_canonical.ply, frame_map.json (q per RGB-D frame); the dynamics are physical ESTIMATES.

Kept from the source: the joint type (prismatic, a working approximation: TYPE_UNOBSERVABLE), the axis, q
(0 = the reconstruction's canonical state = start of the recording) and the visuals. Added:
* joint frame: origin = centre of the moving part's box at q = 0, +Z = the joint axis;
* stops (per object, see OBJECTS: a plateau of the recorded q or a stated estimate);
* collision: one box per part from the opaque Gaussians (connected clusters with >= MIN_CLUSTER_FRAC of the
  largest one's Gaussians, p1-p99 extents): moving = box with one edge along the axis (minimal-area
  cross-section), static = gravity-aligned box (minimal-area footprint). The static box is then kept clear of
  the recorded tool path (tip + TIP_BACK of the tool axis, + CLEARANCE): the face that needs the smallest cut
  is moved in (the robot reaches into the body to push the part, e.g. the dog's battery). The moving box is
  calibrated to the recorded contact: at the motion onset (first |q - q_start| > ONSET) the recorded tool tip
  touches its pushed face (the -axis face when q increases, +axis when it decreases): the pushed face is moved
  to the tip, and the box grows sideways to contain the tip's path while pushing (onset -> extreme q; e.g. along
  the black box's lip, since the real lid rotates and the tip slides along it). This absorbs the unverified robot-camera
  registration (cm) and the poorly reconstructed contact features (a lid lip, a dark battery end);
* inertials: moving = the identified mass (box inertia, irrelevant for a slide), static = an estimate (fixed base).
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
from scipy import ndimage
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SSD = Path("/media/samuelemara/Extreme SSD/Samuele")
RESULTS = SSD / "results_29_11_26"
FA = RESULTS / "forceartgs_joint_aware"
OPAQUE = 0.5          # Gaussians with opacity above this define the geometry
VOXEL = 0.01          # m: voxel size of the connected-cluster filter
MIN_CLUSTER_FRAC = 0.5  # keep the clusters with at least this fraction of the largest cluster's Gaussians
TOOL_Z = 0.1876174    # m: pointed_tip T_ee_tcp z (robot_tool.json)
TIP_BACK = 0.05       # m: tool length behind the tip that must stay out of the static box
CLEARANCE = 0.01      # m: tool radius + margin
TIP_R = 0.006         # m: pointed_tip radius (robots/doosan.py TOOLS)
ONSET = 0.003         # m: the part starts moving when |q - q_start| exceeds this
MEASUREMENTS = SSD / "Backup_09_10_26/Sapien/output/real_robot_measurements"
EFFORT, VELOCITY = 100.0, 1.0   # URDF <limit> attributes (not used by the twin)

OBJECTS = {
    "black_box": {
        "describe": "black polypropylene hard case on a cardboard box; the lid is lifted (a hinge in reality, "
                    "the asset's working model is a slide along the lid-lift direction)",
        "source": "asset",
        "asset": REPO / "assets/real_objects/final_black_box_episode_000000/v000",
        "joint_states": RESULTS / "joint_states_extended/final_black_box_episode_000000/authority_v000/joint_states.npz",
        "stops": {"lower": ("start", "lid closed (start plateau): the lid cannot go into the case"),
                  "upper": (0.15, "estimate: the slide has no physical end; the robot left the lid at 0.117 m")},
        "static_mass": (1.5, "~3 mm PP shell of the case body (examples/real/dynamics.yaml)"),
        # the robot flange / tool move with the lid and were segmented as moving: keep the lid (case footprint)
        "moving_in_static_footprint": 0.01,
    },
    "orange_suitecase": {
        "describe": "hard-shell cabin trolley on a cardboard box; the telescopic handle is pushed in",
        "source": "asset",
        "asset": REPO / "assets/real_objects/final_orange_suitecase_episode_000000/v000",
        "joint_states": RESULTS / "joint_states_extended/final_orange_suitecase_episode_000000/authority_v000/"
                                  "joint_states.npz",
        "stops": {"lower": ("end", "handle collapsed (end plateau: the grip rests on the shell)"),
                  "upper": ("start", "handle fully extended (start plateau: the tubes lock out)")},
        "static_mass": (3.5, "empty hard-shell cabin trolley (examples/real/dynamics.yaml)"),
    },
    "robot_dog": {
        "describe": "quadruped robot dog on a wooden box; the battery module in its back slides sideways (+y) "
                    "when pushed",
        "source": "handoff",
        "handoff": FA / "final_robot_dog_episode_000000_multiview_cams001-002_i74-176_fall_s2_joint_aware_full/"
                        "parttwin_handoff/diagnostic_prismatic",
        "stops": {"lower": (0.0, "battery at the start (q = 0, reconstruction anchor frame 74): not pulled further "
                                 "out in the recording"),
                  "upper": (0.10, "estimate: observed max 0.096 m (frame ~138), then it settles at 0.090 m")},
        "dynamics": {"mass": (1.0, "kg, estimate: quadruped battery pack ~1 kg"),
                     "damping": (2.0, "N s/m, estimate: plastic rails"),
                     "friction": (3.0, "N, estimate: the pack stays where it is left (> its gravity load 0.14 N)")},
        "static_mass": (12.0, "estimate: quadruped of this size (fixed base, no dynamic effect)"),
    },
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def T_of(origin) -> np.ndarray:
    T = np.eye(4)
    if origin is not None:
        T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in origin.get("rpy", "0 0 0").split()]).as_matrix()
        T[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return T


def Rz(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fmt(v):
    return " ".join(f"{float(x):.9g}" for x in v)


def rpy(R):
    return Rotation.from_matrix(R).as_euler("xyz")  # URDF rpy = fixed-axis X, Y, Z


def box_inertia(m, size, R=np.eye(3)):
    x, y, z = size
    return R @ np.diag(m / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])) @ R.T


def opaque_world(ply: Path, T_W_P: np.ndarray) -> np.ndarray:
    from parttwin1d.assets.gaussian_ply import load_gaussian_ply

    g = load_gaussian_ply(ply)
    x = np.asarray(g.means, np.float64)[np.asarray(g.opacities, np.float64).reshape(-1) > OPAQUE]
    return x @ T_W_P[:3, :3].T + T_W_P[:3, 3]


def main_clusters(x: np.ndarray) -> np.ndarray:
    """Points of the 26-connected clusters of occupied VOXEL cells with >= MIN_CLUSTER_FRAC of the largest
    cluster's Gaussians (drops strays; keeps e.g. both tubes of a handle)."""
    ijk = np.floor((x - x.min(0)) / VOXEL).astype(int)
    occ = np.zeros(ijk.max(0) + 1, bool)
    occ[tuple(ijk.T)] = True
    lab, n = ndimage.label(occ, np.ones((3, 3, 3)))
    lab = lab[tuple(ijk.T)]
    sizes = np.bincount(lab, minlength=n + 1)  # Gaussians per cluster
    return x[sizes[lab] >= MIN_CLUSTER_FRAC * sizes.max()]


def tool_path(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Recorded tool (all 50 Hz samples): timestamps and points tip .. tip - TIP_BACK along the tool axis."""
    m = np.load(MEASUREMENTS / f"final_{name}_episode_000000" / "measurements.npz")
    R = Rotation.from_rotvec(m["ee_rotvec_rad"]).as_matrix()
    tip = m["ee_position_m"] + R[:, :, 2] * TOOL_Z
    back = np.linspace(0.0, TIP_BACK, 6)
    return m["timestamp_s"], tip[:, None, :] - back[None, :, None] * R[:, None, :, 2]


def inside_depth(p, c, R, size):
    """Per point: depth inside the box (> 0 inside, distance to the nearest face)."""
    l = (p - c) @ R
    return (size / 2 - np.abs(l)).min(-1)


def clear_box(c, R, size, pts):
    """Move in the one face of the box (c, R, size) that needs the smallest cut so pts (+ CLEARANCE) are outside."""
    l = (pts.reshape(-1, 3) - c) @ R
    h = size / 2 + CLEARANCE
    hit = (np.abs(l) < h).all(1)
    if not hit.any():
        return c, size, None
    best = None
    for ax in range(3):
        for sg in (-1.0, 1.0):
            cut = float((h[ax] - sg * l[hit, ax]).max())    # face sg*ax moves in to CLEARANCE below the points
            if best is None or cut < best[0]:
                best = (cut, ax, sg)
    cut, ax, sg = best
    size2 = size.copy()
    size2[ax] -= cut
    if size2[ax] < 0.2 * size[ax]:
        raise ValueError(f"tool path clearance would remove {cut:.3f} m of a {size[ax]:.3f} m box side")
    return c - R[:, ax] * sg * cut / 2, size2, {"face": f"{'+-'[sg < 0]}{'xyz'[ax]} (box frame)", "cut_m": cut,
                                                "path_points_inside": int(hit.sum())}


def box_about(x: np.ndarray, z: np.ndarray, steps=180):
    """Box with one edge along the unit z and the minimal-area p1-p99 cross-section: centre, R (z = col 3), size."""
    ref = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = ref - (ref @ z) * z
    e1 /= np.linalg.norm(e1)
    R0 = np.column_stack([e1, np.cross(z, e1), z])
    p = x @ R0
    best = None
    for yaw in np.linspace(0.0, np.pi / 2, steps, endpoint=False):
        y = p @ Rz(yaw)
        lo, hi = np.percentile(y, 1, axis=0), np.percentile(y, 99, axis=0)
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, yaw, lo, hi)
    _, yaw, lo, hi = best
    R = R0 @ Rz(yaw)
    return R @ (0.5 * (lo + hi)), R, hi - lo


def contact_calibrate(c, R, size, tr, t_path, path):
    """Moving box (q = 0, +Z = axis) adjusted so the recorded tip touches the pushed face at the motion onset."""
    ok, q, t = tr["valid"], tr["q"], tr["timestamp_s"]
    q0 = float(np.median(q[ok][:5]))
    on = int(np.flatnonzero(ok & (np.abs(q - q0) > ONSET))[0])
    sgn = np.sign(q[on] - q0)
    tip = path[np.argmin(np.abs(t_path - t[on])), 0]
    l = (tip - c) @ R
    l[2] -= q[on]                                         # in the box frame at q = 0
    lo, hi = -size / 2, size / 2
    lo0, hi0 = lo.copy(), hi.copy()
    t_end = t[ok][np.argmax(sgn * q[ok])]                 # extreme q: end of the push
    push = (t_path >= t[on]) & (t_path <= t_end)
    lp = (path[push, 0] - c) @ R                          # lateral tip path while pushing (box frame)
    lp = np.vstack([lp, l])
    lo[:2], hi[:2] = np.minimum(lo[:2], lp[:, :2].min(0) - CLEARANCE), np.maximum(hi[:2], lp[:, :2].max(0) + CLEARANCE)
    if sgn > 0:
        lo[2] = l[2] + TIP_R
    else:
        hi[2] = l[2] - TIP_R
    if hi[2] - lo[2] < 0.01:
        raise ValueError(f"contact calibration leaves a {hi[2] - lo[2]:.3f} m thick moving box")
    rep = {"onset_rgbd_frame": int(tr["rgbd_frame"][on]), "onset_t_s": float(t[on]), "onset_q": float(q[on]),
           "push_end_t_s": float(t_end),
           "pushed_face": "-axis" if sgn > 0 else "+axis",
           "tip_in_box_frame_q0": l.tolist(), "face_moves_m": {"-x": float(lo0[0] - lo[0]), "+x": float(hi[0] - hi0[0]),
                                                                "-y": float(lo0[1] - lo[1]), "+y": float(hi[1] - hi0[1]),
                                                                "-axis": float(lo0[2] - lo[2]),
                                                                "+axis": float(hi[2] - hi0[2])}}
    return c + R @ (0.5 * (lo + hi)), hi - lo, rep


def load_source(o: dict) -> dict:
    if o["source"] == "asset":
        a = o["asset"]
        src = ET.parse(a / "model.urdf").getroot()
        est = json.loads((a / "STATUS.json").read_text())["estimate"]
        j = src.find("joint")
        if j.get("type") != "prismatic" or est["joint_type"] != "prismatic":
            raise ValueError(f"{a}: expected a prismatic asset")
        if np.abs(T_of(j.find("origin")) - np.eye(4)).max() > 1e-12:
            raise ValueError(f"{a}: expected the joint frame = world")
        link = {lk.get("name"): lk for lk in src.findall("link")}
        T_W_P = T_of(link["static_link"].find("visual/origin"))
        if np.abs(T_of(link["moving_link"].find("visual/origin")) - T_W_P).max() > 1e-12:
            raise ValueError(f"{a}: expected the same canonical frame for both parts")
        m = float(link["moving_link"].find("inertial/mass").get("value"))
        c, Td = float(j.find("dynamics").get("damping")), float(j.find("dynamics").get("friction"))
        if abs(m - est["M"]) > 1e-9 * est["M"] or abs(c - est["c"]) > 1e-9 or abs(Td - est["Td"]) > 1e-9:
            raise ValueError(f"{a}: URDF dynamics differ from STATUS.json estimate")
        z = np.load(o["joint_states"])
        traj = {"source_frame": z["source_frame_index"], "rgbd_frame": z["rgbd_frame_index"],
                "timestamp_s": z["timestamp_s"], "q": z["q"], "sigma_q": z["q_sigma"],
                "valid": z["q_valid"].astype(bool)}
        return {"axis": np.array([float(v) for v in j.find("axis").get("xyz").split()]), "joint": j.get("name"),
                "T_W_P": T_W_P, "ply": {p: a / f"gaussians/{p}_canonical.ply" for p in ("static", "moving")},
                "mass": m, "damping": c, "friction": Td, "traj": traj, "est": est,
                "inputs": {"model.urdf": a / "model.urdf", "STATUS.json": a / "STATUS.json",
                           "joint_states.npz": o["joint_states"]},
                "identified": True}
    h = o["handoff"]
    d = json.loads((h / "articulated_3dgs_handoff.json").read_text())
    if d["joint"]["type"] != "prismatic" or d["joint"]["reference_frame"] != "Wc":
        raise ValueError(f"{h}: expected a prismatic joint in Wc")
    T_W_P = np.asarray(d["parts"]["static"]["T_Wc_P"], float)
    if np.abs(np.asarray(d["parts"]["moving"]["T_Wc_P"]) - T_W_P).max() > 1e-12:
        raise ValueError(f"{h}: expected the same canonical frame for both parts")
    rows = json.loads((h / "frame_map.json").read_text())["rows"]
    traj = {"source_frame": np.array([r["source_frame_index"] for r in rows]),
            "rgbd_frame": np.array([r["original_frame"] for r in rows]),
            "timestamp_s": np.array([r["timestamp_s"] for r in rows]), "q": np.array([r["q"] for r in rows]),
            "sigma_q": np.array([r["q_uncertainty"] for r in rows]),
            "valid": np.array([bool(r["q_valid"]) for r in rows])}
    dyn = o["dynamics"]
    return {"axis": np.asarray(d["joint"]["axis_Wc"], float), "joint": "articulation_joint", "T_W_P": T_W_P,
            "ply": {p: h / d["parts"][p]["ply"] for p in ("static", "moving")},
            "mass": dyn["mass"][0], "damping": dyn["damping"][0], "friction": dyn["friction"][0], "traj": traj,
            "est": None, "inputs": {"articulated_3dgs_handoff.json": h / "articulated_3dgs_handoff.json",
                                    "frame_map.json": h / "frame_map.json"},
            "identified": False}


def plateau(t, q, ok, where):
    s = ok & ((t <= t.min() + 0.1 * (t.max() - t.min())) if where == "start"
              else (t >= t.min() + 0.75 * (t.max() - t.min())))
    if q[s].std() > 0.003:
        raise ValueError(f"no {where} plateau (std {q[s].std():.4f} m)")
    return float(np.median(q[s])), float(q[s].std())


def make(name: str) -> dict:
    o = OBJECTS[name]
    s = load_source(o)
    out = HERE.parent / f"{name}_estimated"
    (out / "visual").mkdir(parents=True, exist_ok=True)
    axis = s["axis"] / np.linalg.norm(s["axis"])
    T_W_P = s["T_W_P"]
    tr = s["traj"]

    stops, stop_basis = {}, {}
    for k, (v, basis) in o["stops"].items():
        if isinstance(v, str):
            v, sd = plateau(tr["timestamp_s"], tr["q"], tr["valid"], v)
            basis = f"{basis}; median {v:.4f} m, std {sd:.4f} m"
        stops[k], stop_basis[k] = float(v), basis
    if not stops["lower"] < stops["upper"]:
        raise ValueError(f"{name}: stops {stops}")

    xs = main_clusters(opaque_world(s["ply"]["static"], T_W_P))
    b_c, b_R, b_size = box_about(xs, np.array([0.0, 0.0, 1.0]))
    xm = opaque_world(s["ply"]["moving"], T_W_P)
    if "moving_in_static_footprint" in o:
        lx = (xm - b_c) @ b_R
        xm = xm[(np.abs(lx[:, :2]) <= b_size[:2] / 2 + o["moving_in_static_footprint"]).all(1)]
    xm = main_clusters(xm)
    m_c, m_R, m_size = box_about(xm, axis)
    m_size_raw = m_size.copy()

    # the recorded tool path vs the boxes: the moving box is calibrated to the contact onset, the static box is
    # cut clear of the path
    t_path, path = tool_path(name)
    m_c, m_size, calib = contact_calibrate(m_c, m_R, m_size, tr, t_path, path)
    b_c, b_size, clear = clear_box(b_c, b_R, b_size, path)
    ok = tr["valid"]
    q_path = np.interp(t_path, tr["timestamp_s"][ok], tr["q"][ok])   # held at the ends outside the record
    tool_in_moving = inside_depth(path - q_path[:, None, None] * axis, m_c, m_R, m_size).max(1)
    before = t_path < calib["onset_t_s"] - 0.1
    tip_in_static = inside_depth(path.reshape(-1, 3), b_c, b_R, b_size)

    T_j = np.eye(4)
    T_j[:3, :3], T_j[:3, 3] = m_R, m_c           # joint frame = moving box frame at q = 0, +Z = axis
    T_link_Pm = np.linalg.inv(T_j) @ T_W_P
    m = s["mass"]
    Im = box_inertia(m, m_size)
    ms = o["static_mass"][0]
    Ib = box_inertia(ms, b_size, b_R)

    for part in ("static", "moving"):
        dst = out / f"visual/{part}.ply"
        if not dst.is_file() or sha256(dst) != sha256(s["ply"][part]):
            shutil.copy2(s["ply"][part], dst)
    with open(out / "joint_trajectory.csv", "w") as f:
        f.write("source_frame,rgbd_frame,timestamp_s,q,sigma_q,valid\n")
        for row in zip(tr["source_frame"], tr["rgbd_frame"], tr["timestamp_s"], tr["q"], tr["sigma_q"], tr["valid"]):
            f.write("%d,%d,%.6f,%.9g,%.6g,%d\n" % row)

    kind = "identified (forceartgs g9 estimated asset)" if s["identified"] else "ESTIMATED (not identified)"
    urdf = f"""<?xml version="1.0"?>
<!-- GENERATED by examples/real/estimated_prismatic/make_model.py - edit the script, not this file.
     {name} (final_{name}_episode_000000): {o['describe']}.
     Joint: the ForceArtGS working slide (TYPE_UNOBSERVABLE: an approximation), its axis and q; joint frame +Z =
     axis, origin = moving box centre at q = 0. Dynamics along the axis {kind}. Added (see physics.yaml):
     collision boxes, joint stops, static inertial. Visuals = 3DGS PLYs (not triangle meshes). -->
<robot name="{name}_estimated">
  <link name="static_link">
    <visual name="static_3dgs"><origin xyz="{fmt(T_W_P[:3, 3])}" rpy="{fmt(rpy(T_W_P[:3, :3]))}"/><geometry><mesh filename="visual/static.ply"/></geometry></visual>
    <inertial><origin xyz="{fmt(b_c)}"/><mass value="{ms}"/>
      <inertia ixx="{Ib[0, 0]:.6g}" iyy="{Ib[1, 1]:.6g}" izz="{Ib[2, 2]:.6g}" ixy="{Ib[0, 1]:.6g}" ixz="{Ib[0, 2]:.6g}" iyz="{Ib[1, 2]:.6g}"/></inertial>
    <collision name="body"><origin xyz="{fmt(b_c)}" rpy="{fmt(rpy(b_R))}"/><geometry><box size="{fmt(b_size)}"/></geometry></collision>
  </link>
  <link name="moving_link">
    <visual name="moving_3dgs"><origin xyz="{fmt(T_link_Pm[:3, 3])}" rpy="{fmt(rpy(T_link_Pm[:3, :3]))}"/><geometry><mesh filename="visual/moving.ply"/></geometry></visual>
    <inertial><origin xyz="0 0 0"/><mass value="{m:.12g}"/>
      <inertia ixx="{Im[0, 0]:.6g}" iyy="{Im[1, 1]:.6g}" izz="{Im[2, 2]:.6g}" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision name="moving"><origin xyz="0 0 0"/><geometry><box size="{fmt(m_size)}"/></geometry></collision>
  </link>
  <joint name="{s['joint']}" type="prismatic">
    <parent link="static_link"/><child link="moving_link"/>
    <origin xyz="{fmt(m_c)}" rpy="{fmt(rpy(m_R))}"/>
    <axis xyz="0 0 1"/>
    <limit lower="{stops['lower']:.6f}" upper="{stops['upper']:.6f}" effort="{EFFORT}" velocity="{VELOCITY}"/>
    <dynamics damping="{s['damping']:.12g}" friction="{s['friction']:.12g}"/>
  </joint>
</robot>
"""
    (out / "model.urdf").write_text(urdf)
    if s["identified"]:
        dyn = {"source": "STATUS.json estimate + model.urdf (forceartgs g9), unchanged; law identified with "
                         "gravity ZERO (scene config: sim.object_gravity false)",
               "moving_mass_kg": m, "damping_Ns_m": s["damping"], "coulomb_friction_N": s["friction"],
               "method": s["est"]["method"], "rmse_over_sigma": s["est"].get("physx_rmse_over_sigma")}
    else:
        dyn = {"source": "NOT identified (" + json.loads((REPO / f"assets/real_objects/final_{name}_episode_000000/"
                                                                 "row.json").read_text())["r2r_status"][:90]
                         + "...): physical estimates, gravity on",
               **{k: {"value": v, "basis": b} for k, (v, b) in o["dynamics"].items()}}
    prov = {
        "object": name, "describe": o["describe"],
        "inputs": {k: str(v) for k, v in s["inputs"].items()},
        "hashes": {**{k: sha256(v) for k, v in s["inputs"].items()},
                   "visual/static.ply": sha256(out / "visual/static.ply"),
                   "visual/moving.ply": sha256(out / "visual/moving.ply")},
        "frames": {"world": "robot base_link = capture world Wc = static_link; T_world_root = identity",
                   "joint": "prismatic, axis = the source axis; joint frame +Z = axis, origin = moving box centre "
                            "at q = 0 (q unchanged)",
                   "axis_world": axis.tolist(),
                   "T_link_ply": {"static_link": T_W_P.tolist(), "moving_link": T_link_Pm.tolist()}},
        "dynamics": dyn,
        "assumptions": {
            "stops_m": {k: {"value": stops[k], "basis": stop_basis[k]} for k in ("lower", "upper")},
            "static_mass_kg": {"value": ms, "basis": o["static_mass"][1]},
            "collision": {
                "moving": {"centre_world_q0": m_c.tolist(), "size_xy_axis": m_size.tolist(), "points": len(xm),
                           "size_from_gaussians": m_size_raw.tolist(), "contact_calibration": calib,
                           "basis": "box with one edge along the axis, minimal-area p1-p99 cross-section of the "
                                    "main connected clusters of opaque moving Gaussians"
                                    + (" inside the static footprint (robot tool segmented as moving)"
                                       if "moving_in_static_footprint" in o else "")},
                "static": {"centre_world": b_c.tolist(), "size": b_size.tolist(), "points": len(xs),
                           "basis": "gravity-aligned box, minimal-area p1-p99 footprint of the main connected "
                                    "clusters of opaque static Gaussians",
                           "tool_path_clearance": clear or "none needed"},
                "recorded_tool": {"max_depth_in_moving_box_before_onset_m": float(tool_in_moving[before].max()),
                                  "max_depth_in_moving_box_m": float(tool_in_moving.max()),
                                  "max_depth_in_static_box_m": float(tip_in_static.max()),
                                  "basis": "measurements.npz EE + T_ee_tcp; moving box at the recorded q (> 0 = "
                                           "inside)"},
                "note": "one solid box per part; they may overlap (parent/child links of an articulation do not "
                        "collide); the support (cardboard / wooden box) is not modelled"},
            "not_modelled": ["the real joint type (a slide is the working approximation)", "support box / table",
                             "contact material: ManiSkill default (friction 0.3, restitution 0)"],
        },
    }
    prov = json.loads(json.dumps(prov, default=float))
    (out / "physics.yaml").write_text("# GENERATED by examples/real/estimated_prismatic/make_model.py\n"
                                      + yaml.safe_dump(prov, sort_keys=False, width=110))
    print(f"[{name}] wrote {out / 'model.urdf'}: stops [{stops['lower']:.4f}, {stops['upper']:.4f}] m; moving box "
          f"{np.round(m_size, 3).tolist()} m ({len(xm)} Gaussians); static box {np.round(b_size, 3).tolist()} m "
          f"({len(xs)}), bottom z {b_c[2] - b_size[2] / 2:+.3f} m, tool clearance {clear}; contact calibration: onset frame "
          f"{calib['onset_rgbd_frame']}, face moves {{{', '.join(f'{k} {v * 1e3:+.0f}' for k, v in calib['face_moves_m'].items() if abs(v) > 1e-4)}}} mm; "
          f"tool in the moving box before the onset {tool_in_moving[before].max() * 1e3:+.0f} mm, in the static box {tip_in_static.max() * 1e3:+.0f} mm; mass {m:.4g} kg, c {s['damping']:.4g}, "
          f"Td {s['friction']:.4g}")
    print(f"[{name}] moving_link T_link_ply:\n" + "\n".join(
        f"      - [{', '.join(repr(round(float(v), 12)) for v in r)}]" for r in T_link_Pm))
    return {"out": out, "T_link_Pm": T_link_Pm, "T_W_P": T_W_P}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("objects", nargs="*", help=f"any of {list(OBJECTS)} (default: all)")
    a = ap.parse_args(argv)
    bad = set(a.objects) - set(OBJECTS)
    if bad:
        ap.error(f"unknown objects {sorted(bad)}; choose from {list(OBJECTS)}")
    for name in a.objects or OBJECTS:
        make(name)


if __name__ == "__main__":
    main()
