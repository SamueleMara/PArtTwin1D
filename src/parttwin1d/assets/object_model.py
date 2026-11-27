"""Simulation model (URDF + physics provenance) for a RigEuler3DGS Phase-5 sim asset.

The asset ships visuals + kinematics only (``BLOCKED_MISSING_PHYSICS``). This writes a URDF
whose kinematics are copied unchanged from ``asset.yaml`` and whose collision / inertia /
stops / hinge friction are *estimated* from the splats and the reconstructed trajectory.
Every number goes into ``physics.yaml`` with its basis. Same principles as the hand-built red
fridge model (``examples/real/red_fridge_ep0/make_model.py``), generalised:

* static.ply may also contain room walls / table: only the connected cluster of static
  Gaussians that touches the moving part is kept (2 cm voxel connectivity).
* body: hollow, gravity-aligned box (yaw from the minimum-area footprint) with the face the
  closed moving part covers left open (doors, lids, drawers close an opening).
* moving part: oriented box from a 3-D PCA of its Gaussians (p2-p98 per axis).
* closed stop: the observed end of the trajectory at which the moving part is nearest the body;
  open stop: 110 deg (revolute) or 90 % of the part's length along the axis (prismatic) beyond.
* mass: 120 kg/m^3 over the moving box volume (thin-walled shells; the fridge door: ~1 kg),
  clamped to [0.05, 3] kg.
* body: the open face is the one whose outward normal best matches the direction in which the
  moving part's centre moves when it opens (drawer pulled out, lid lifted, door swung out).
* friction: a small default (the "stays put" evidence used for the fridge is not available in
  general: in these recordings the robot is still touching the part at the end).
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

DENSITY = 120.0
MASS_RANGE = (0.05, 3.0)
REVOLUTE_OPENING = np.radians(110.0)
PRISMATIC_TRAVEL = 0.9
DEFAULT_FRICTION = {"revolute": 0.05, "prismatic": 1.0}   # N·m / N
DAMPING = {"revolute": 0.02, "prismatic": 2.0}            # N·m·s/rad / N·s/m
OPAQUE = 0.5
VOXEL = 0.02


def _opaque(ply):
    from .gaussian_ply import load_gaussian_ply

    g = load_gaussian_ply(ply)
    return np.asarray(g.means, np.float64)[np.asarray(g.opacities).reshape(-1) > OPAQUE]


def _rot_axis(axis, q):
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.asarray(axis) * q).as_matrix()


def _moving_at(xl, T_pj, jtype, q):
    """Moving Gaussians (link frame, J0 with +Z = axis) -> world at joint value q."""
    if jtype == "revolute":
        M = _rot_axis([0, 0, 1], q)
        x = xl @ M.T
    else:
        x = xl + np.array([0, 0, q])
    return x @ T_pj[:3, :3].T + T_pj[:3, 3]


def _cluster_touching(xs, xm, voxel=VOXEL):
    """Static points in the voxel-connected component(s) that touch the moving part."""
    from scipy import ndimage

    lo = np.minimum(xs.min(0), xm.min(0)) - voxel
    idx = np.floor((xs - lo) / voxel).astype(int)
    shape = idx.max(0) + 3
    grid = np.zeros(shape, bool)
    grid[tuple(idx.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    midx = np.floor((xm - lo) / voxel).astype(int)
    midx = midx[(midx >= 0).all(1) & (midx < shape).all(1)]
    touch = set()
    near = ndimage.binary_dilation(np.zeros(shape, bool) | _mark(shape, midx), iterations=2)
    touch = set(np.unique(lab[near & (lab > 0)]).tolist())
    if not touch:  # fall back: the largest component
        sizes = ndimage.sum(grid, lab, range(1, n + 1))
        touch = {int(np.argmax(sizes)) + 1}
    keep = np.isin(lab[tuple(idx.T)], list(touch))
    return xs[keep], {"components": int(n), "kept_components": sorted(int(t) for t in touch),
                      "kept_fraction": float(keep.mean())}


def _mark(shape, idx):
    m = np.zeros(shape, bool)
    m[tuple(idx.T)] = True
    return m


def _obb3(p):
    """Robust oriented box (PCA): centre, R (columns = axes, right-handed), size."""
    c = p.mean(0)
    _, V = np.linalg.eigh(np.cov((p - c).T))
    R = V[:, ::-1].copy()
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    loc = (p - c) @ R
    lo, hi = np.percentile(loc, 2, 0), np.percentile(loc, 98, 0)
    return c + R @ (0.5 * (lo + hi)), R, hi - lo


def _footprint_box(p):
    """Gravity-aligned box: yaw from the minimum-area p2-p98 footprint rectangle."""
    best = None
    for yaw in np.radians(np.arange(0.0, 90.0, 0.5)):
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        loc = p @ R
        lo, hi = np.percentile(loc, 2, 0), np.percentile(loc, 98, 0)
        area = (hi - lo)[0] * (hi - lo)[1]
        if best is None or area < best[0]:
            best = (area, R, lo, hi)
    _, R, lo, hi = best
    return R @ (0.5 * (lo + hi)), R, hi - lo


def _box_inertia(m, size, R):
    x, y, z = size
    return R @ np.diag(m / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])) @ R.T


def _fmt(v):
    return " ".join(f"{float(x):.9g}" for x in v)


def _rpy(R):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(R).as_euler("xyz")


def _contact_margin(m_c, m_R, m_size, T_pj, jtype, frames, q, tcp, tool_radius=0.006, cap=0.05):
    """Grow the moving box towards the recorded tool tip so that the tip touches it while the part moves.

    Returns (centre, size, report). Only frames where the part is actually moving are used; the
    distance is measured in the moving link frame at the recorded q.
    """
    dq = np.abs(np.gradient(q))
    moving = dq > 0.2 * dq.max() if dq.max() > 0 else np.zeros(len(q), bool)
    Tinv = np.linalg.inv(T_pj)
    outs = []  # tip offset beyond the box, per box axis (box frame)
    for f, qq, mv in zip(frames, q, moving):
        k = 2 * int(f)
        if not mv or k >= len(tcp):
            continue
        p = Tinv[:3, :3] @ tcp[k] + Tinv[:3, 3]           # J0 frame at q = 0 ...
        if jtype == "revolute":
            p = _rot_axis([0, 0, 1], -qq) @ p              # ... undo the joint motion
        else:
            p = p - np.array([0, 0, qq])
        loc = m_R.T @ (p - m_c)
        outs.append(np.abs(loc) - m_size / 2 - tool_radius)
    if not outs:
        return m_c, m_size, {"frames": 0}
    outs = np.array(outs)
    beyond = np.maximum(outs, 0.0)
    dist = np.linalg.norm(beyond, axis=1)
    rep = {"frames": int(len(outs)), "tip_gap_before_m": {"median": float(np.median(dist)), "max": float(dist.max())}}
    if np.median(dist) < 0.003:
        rep["applied"] = False
        return m_c, m_size, rep
    # grow each face by the median gap of the frames in which the tip lies beyond it (signed side)
    c, size = m_c.copy(), m_size.copy()
    for ax in range(3):
        g = np.median(beyond[:, ax])
        if g <= 0.0:
            continue
        g = min(g + 0.002, cap)  # 2 mm overlap while pushing (tool and part move together in the recording)
        # which side: the sign of the tip's box coordinate on that axis (majority)
        sides = []
        for f, qq, mv in zip(frames, q, moving):
            k = 2 * int(f)
            if not mv or k >= len(tcp):
                continue
            pp = Tinv[:3, :3] @ tcp[k] + Tinv[:3, 3]
            pp = _rot_axis([0, 0, 1], -qq) @ pp if jtype == "revolute" else pp - np.array([0, 0, qq])
            sides.append(np.sign((m_R.T @ (pp - m_c))[ax]))
        sgn = 1.0 if np.mean(sides) >= 0 else -1.0
        size[ax] += g
        c = c + m_R[:, ax] * sgn * g / 2
    rep["applied"] = True
    rep["grown_box"] = {"centre": c.tolist(), "size": size.tolist()}
    return c, size, rep


def _contact_pad(T_pj, jtype, frames, q, tcp, tool_radius=0.006, pad=(0.03, 0.03, 0.02), max_drift=0.03):
    """Collision pad on the moving link at the observed contact point (data-driven contact).

    While the part moves in the recording, the tool tip pushes it; in the part's own frame the tip
    is then (nearly) fixed. The pad is placed there, its thin side along the part's motion at that
    point, so that the tip touches the pad's back face and pushes it the way the real tool did.
    Returns (centre, R, size, report) or (None, None, None, report) if the tip drifts more than
    ``max_drift`` in the part frame (kinematics inconsistent with the tool path).
    """
    dq = np.gradient(q)
    moving = np.abs(dq) > 0.2 * np.abs(dq).max() if np.abs(dq).max() > 0 else np.zeros(len(q), bool)
    Tinv = np.linalg.inv(T_pj)
    pts, signs = [], []
    for f, qq, mv, d in zip(frames, q, moving, dq):
        k = 2 * int(f)
        if not mv or k >= len(tcp):
            continue
        p = Tinv[:3, :3] @ tcp[k] + Tinv[:3, 3]
        p = _rot_axis([0, 0, 1], -qq) @ p if jtype == "revolute" else p - np.array([0, 0, qq])
        pts.append(p)
        signs.append(np.sign(d))
    if not pts:
        return None, None, None, {"frames": 0}
    P = np.array(pts)
    drift = np.percentile(P, 95, 0) - np.percentile(P, 5, 0)
    rep = {"frames": len(P), "tip_drift_in_part_frame_m": drift.tolist()}
    if np.linalg.norm(drift) > max_drift:
        rep["applied"] = False
        rep["reason"] = (f"tool tip drifts {np.linalg.norm(drift) * 1e3:.0f} mm in the part frame while the part moves: "
                         "the reconstructed joint does not match the tool path")
        return None, None, None, rep
    pc = np.median(P, 0)
    s = float(np.sign(np.sum(signs)))  # direction of q during the push
    if jtype == "revolute":
        d = np.cross([0, 0, 1.0], pc)
        d[2] = 0.0
    else:
        d = np.array([0, 0, 1.0])
    d = s * d / (np.linalg.norm(d) + 1e-12)  # motion of the part at the contact point
    # pad frame: x along the motion, z along the joint axis if possible
    z = np.array([0, 0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0, 0])
    y = np.cross(z, d)
    y /= np.linalg.norm(y)
    z = np.cross(d, y)
    R = np.column_stack([d, y, z])
    size = np.array([pad[2], pad[0], pad[1]])
    centre = pc + d * (tool_radius + size[0] / 2 - 0.002)  # 2 mm overlap while pushing
    rep.update({"applied": True, "contact_point_link": pc.tolist(), "motion_dir_link": d.tolist(),
                "pad_centre_link": centre.tolist(), "pad_size": size.tolist()})
    return centre, R, size, rep


def _carve(m_c, m_R, m_size, T_pj, jtype, frames, q, tcp, tool_radius=0.006, max_frac=0.7):
    """Shrink the moving box so that no recorded tool-tip position lies inside it (free space).

    The part's pose at robot sample k is the reconstructed q interpolated at k (RGB-D frame f =
    sample 2f; before / after the trajectory: its first / last value). Each penetrating tip point
    is excluded through the box face that needs the least shrink; per face the maximum is applied.
    """
    ks = 2 * np.asarray(frames, float)
    Tinv = np.linalg.inv(T_pj)
    c, size = m_c.copy(), m_size.copy()
    total = np.zeros((3, 2))
    for _ in range(4):
        need = np.zeros((3, 2))
        n_in = 0
        for k in range(len(tcp)):
            qq = float(np.interp(k, ks, q))
            pp = Tinv[:3, :3] @ tcp[k] + Tinv[:3, 3]
            pp = _rot_axis([0, 0, 1], -qq) @ pp if jtype == "revolute" else pp - np.array([0, 0, qq])
            loc = m_R.T @ (pp - c)
            pen = size / 2 + tool_radius - np.abs(loc)
            if (pen > 0).all():
                n_in += 1
                ax = int(np.argmin(pen))
                side = 1 if loc[ax] >= 0 else 0
                need[ax, side] = max(need[ax, side], pen[ax] + 0.001)
        if n_in == 0:
            break
        for ax in range(3):
            for side, sgn in ((0, -1.0), (1, 1.0)):
                d = min(need[ax, side], max(0.0, max_frac * m_size[ax] - total[ax].sum()))
                if d <= 0:
                    continue
                size[ax] -= d
                c = c - m_R[:, ax] * sgn * d / 2
                total[ax, side] += d
    rep = {"shrink_m": {f"{'xyz'[ax]}{'-+'[side]}": float(total[ax, side]) for ax in range(3) for side in (0, 1)
                        if total[ax, side] > 0}, "carved_box": {"centre": c.tolist(), "size": size.tolist()}}
    return c, size, rep


def build(asset_dir, out_dir, name: str | None = None, wall: float = 0.015, measurements=None) -> dict:
    a = Path(asset_dir)
    spec = yaml.safe_load((a / "asset.yaml").read_text())
    jt = spec["joint"]
    jtype = jt["type"]
    if jtype not in ("revolute", "prismatic"):
        raise ValueError(f"{a}: unsupported joint type {jtype}")
    T_pj = np.array(jt["T_parent_joint"], np.float64)
    T_lp = np.array(spec["links"]["moving_link"]["T_link_ply"], np.float64)
    if np.abs(T_lp @ T_pj - np.eye(4)).max() > 1e-9:
        raise ValueError(f"{a}: moving T_link_ply != inv(T_parent_joint)")
    rows = list(csv.DictReader(open(a / jt["trajectory"])))
    q = np.array([float(r["q"]) for r in rows])

    xm_l = _opaque(a / "visual" / "moving.ply") @ T_lp[:3, :3].T + T_lp[:3, 3]
    xs_all = _opaque(a / "visual" / "static.ply")

    # closed end: the observed extreme at which the moving part is nearest the body
    from scipy.spatial import cKDTree

    tree = cKDTree(xs_all[:: max(1, len(xs_all) // 40000)])
    sub = xm_l[:: max(1, len(xm_l) // 5000)]
    gaps = {}
    for qq in (float(q.min()), float(q.max())):
        d, _ = tree.query(_moving_at(sub, T_pj, jtype, qq))
        gaps[qq] = float(np.percentile(d, 10))
    q_closed = min(gaps, key=gaps.get)
    q_open_obs = max(gaps, key=gaps.get)
    sign = 1.0 if q_open_obs > q_closed else -1.0

    xm_closed = _moving_at(xm_l, T_pj, jtype, q_closed)
    xs, clus = _cluster_touching(xs_all, xm_closed)

    # moving part: oriented box in the link frame
    m_c, m_R, m_size = _obb3(xm_l)
    mass = float(np.clip(DENSITY * np.prod(m_size), *MASS_RANGE))  # from the splat box, before contact growth
    contact = {"frames": 0, "note": "no measurements given"}
    pad_c = pad_R = pad_size = None
    if measurements is not None:
        from scipy.spatial.transform import Rotation

        mm = np.load(measurements)
        tcp = mm["ee_position_m"] + Rotation.from_rotvec(mm["ee_rotvec_rad"]).as_matrix()[:, :, 2] * 0.1876174
        fr = np.array([int(r["original_frame"]) for r in rows])
        m_c, m_size, carve = _carve(m_c, m_R, m_size, T_pj, jtype, fr, q, tcp)
        pad_c, pad_R, pad_size, contact = _contact_pad(T_pj, jtype, fr, q, tcp)
        contact["free_space_carving"] = carve
    I_m = _box_inertia(mass, m_size, m_R)
    if jtype == "revolute":
        travel = REVOLUTE_OPENING
        I_axis = I_m[2, 2] + mass * (m_c[0] ** 2 + m_c[1] ** 2)
    else:
        ext = (xm_l[:, 2].max() - xm_l[:, 2].min()) if len(xm_l) else 0.2
        travel = max(PRISMATIC_TRAVEL * float(np.percentile(xm_l[:, 2], 98) - np.percentile(xm_l[:, 2], 2)),
                     abs(q_open_obs - q_closed) * 1.1)
        I_axis = mass
        del ext
    lim = sorted([q_closed, q_closed + sign * travel])

    # body: hollow gravity-aligned box, open on the face the closed moving part covers
    b_c, b_R, b_size = _footprint_box(xs)
    mc_closed = xm_closed.mean(0)
    mc_open = _moving_at(xm_l, T_pj, jtype, q_closed + sign * min(travel, 0.5 if jtype == "revolute" else 0.1)).mean(0)
    d_open = mc_open - mc_closed
    d_open = d_open / (np.linalg.norm(d_open) + 1e-12)
    loc = (mc_closed - b_c) @ b_R
    inside = bool((np.abs(loc) < b_size / 2).all())
    if inside:  # drawer / tray / handle: it leaves the body through the face it moves towards
        # small preference for the upward face on near-ties (a thick lid opening diagonally upwards)
        faces = [(-((b_R[:, ax] * sgn) @ d_open + 0.05 * (b_R[:, ax] * sgn)[2]), ax, sgn)
                 for ax in range(3) for sgn in (-1, 1)]
        face_rule = "closed part inside the body: face along the opening direction (+0.05 bias to up)"
    else:       # lid / door: it covers the face nearest to it when closed
        faces = [(np.linalg.norm(mc_closed - (b_c + b_R[:, ax] * sgn * b_size[ax] / 2)), ax, sgn)
                 for ax in range(3) for sgn in (-1, 1)]
        face_rule = "closed part outside the body: the face it covers (nearest)"
    _, open_ax, open_sgn = min(faces)
    open_normal_w = b_R[:, open_ax] * open_sgn
    walls = {}
    for ax in range(3):
        for sgn in (-1, 1):
            if (ax, sgn) == (open_ax, open_sgn):
                continue
            size = b_size.copy()
            size[ax] = wall
            c = b_c + b_R[:, ax] * sgn * (b_size[ax] / 2 - wall / 2)
            walls[f"{'xyz'[ax]}{'-' if sgn < 0 else '+'}"] = (c, size)
    body_mass = 5.0
    I_b = _box_inertia(body_mass, b_size, b_R)

    # gravity load on the joint over the range, and friction
    gq = np.linspace(lim[0], lim[1], 200)
    gload = []
    for qq in gq:
        com_w = _moving_at(m_c[None], T_pj, jtype, qq)[0]
        axis_w = T_pj[:3, :3] @ np.array([0, 0, 1.0])
        F = mass * np.array([0, 0, -9.81])
        gload.append(float(np.cross(com_w - T_pj[:3, 3], F) @ axis_w) if jtype == "revolute" else float(F @ axis_w))
    gload = np.array(gload)
    head = q[: max(3, int(0.1 * len(q)))]
    q_start = float(np.median(head))
    if head.std() < 0.005 and abs(q_start - q_closed) > 0.02:
        g_start = float(np.interp(q_start, gq, np.abs(gload)))
        friction = max(DEFAULT_FRICTION[jtype], 1.3 * g_start)
        fbasis = (f"the part rests at q={q_start:.3f}, away from its stop, before the robot moves it: friction > "
                  f"gravity load there ({g_start:.3f}) x1.3")
    else:
        friction = DEFAULT_FRICTION[jtype]
        fbasis = "default estimate (the part starts at its stop: no rest-state evidence)"
    damping = DAMPING[jtype]

    obj = name or spec["asset_name"]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    coll = "\n".join(f'    <collision name="wall_{n}"><origin xyz="{_fmt(c)}" rpy="{_fmt(_rpy(b_R))}"/>'
                     f'<geometry><box size="{_fmt(sz)}"/></geometry></collision>' for n, (c, sz) in walls.items())
    unit = "rad" if jtype == "revolute" else "m"
    pad_xml = "" if pad_c is None else (f'\n    <collision name="contact_pad"><origin xyz="{_fmt(pad_c)}" rpy="{_fmt(_rpy(pad_R))}"/>'
                                        f'<geometry><box size="{_fmt(pad_size)}"/></geometry></collision>')
    urdf = f"""<?xml version="1.0"?>
<!-- GENERATED by parttwin build-object (parttwin1d.assets.object_model) from {a}.
     Kinematics: asset.yaml (unchanged). Collision / inertia / stops / friction: ESTIMATES - see physics.yaml. -->
<robot name="{obj}">
  <link name="static_link">
    <inertial><origin xyz="{_fmt(b_c)}"/><mass value="{body_mass}"/>
      <inertia ixx="{I_b[0, 0]:.6g}" iyy="{I_b[1, 1]:.6g}" izz="{I_b[2, 2]:.6g}" ixy="{I_b[0, 1]:.6g}" ixz="{I_b[0, 2]:.6g}" iyz="{I_b[1, 2]:.6g}"/></inertial>
{coll}
  </link>
  <link name="moving_link">
    <inertial><origin xyz="{_fmt(m_c)}"/><mass value="{mass:.6g}"/>
      <inertia ixx="{I_m[0, 0]:.6g}" iyy="{I_m[1, 1]:.6g}" izz="{I_m[2, 2]:.6g}" ixy="{I_m[0, 1]:.6g}" ixz="{I_m[0, 2]:.6g}" iyz="{I_m[1, 2]:.6g}"/></inertial>
    <collision name="moving"><origin xyz="{_fmt(m_c)}" rpy="{_fmt(_rpy(m_R))}"/><geometry><box size="{_fmt(m_size)}"/></geometry></collision>{pad_xml}
  </link>
  <joint name="{jt['name']}" type="{jtype}">
    <parent link="static_link"/><child link="moving_link"/>
    <origin xyz="{_fmt(T_pj[:3, 3])}" rpy="{_fmt(_rpy(T_pj[:3, :3]))}"/>
    <axis xyz="0 0 1"/>
    <limit lower="{lim[0]:.6f}" upper="{lim[1]:.6f}" effort="20" velocity="{5.0 if jtype == 'revolute' else 1.0}"/>
    <dynamics damping="{damping}" friction="{friction:.6g}"/>
  </joint>
</robot>
"""
    (out / "model.urdf").write_text(urdf)
    rep = {
        "asset": str(a), "asset_status": spec["status"],
        "hashes": {"asset.yaml": hashlib.sha256((a / "asset.yaml").read_bytes()).hexdigest()},
        "frames": {"world": "robot base_link = asset capture world (static_link), T_world_root = identity"},
        "kinematics": {"source": "asset.yaml (unchanged)", "type": jtype, "units": unit,
                       "trajectory": [float(q[0]), float(q[-1])], "observed_range": [float(q.min()), float(q.max())]},
        "assumptions": {
            "closed_stop": {"value": q_closed, "basis": "observed end nearest the body (10th-percentile gap "
                            f"{gaps[q_closed] * 1e3:.1f} mm vs {gaps[q_open_obs] * 1e3:.1f} mm at the other end)"},
            "limits": {"value": lim, "basis": f"closed stop + {'110 deg' if jtype == 'revolute' else '90 % of the part length'}"},
            "moving_mass_kg": {"value": mass, "basis": f"{DENSITY} kg/m^3 x box volume, clamped {MASS_RANGE}"},
            "moving_box": {"centre_link": m_c.tolist(), "size": m_size.tolist()},
            "contact_calibration": {**contact, "basis": "the recorded tool tip (radius 6 mm) pushes the part while it "
                                    "moves: a 3x3x2 cm collision pad at the observed contact point, thin side along the "
                                    "part's motion; the part box is first carved so no recorded tip position is inside"},
            "initial_q": {"value": float(q[0]), "basis": "first frame of joint_trajectory.csv"},
            "inertia_about_axis": I_axis,
            "friction": {"value": friction, "unit": "N·m" if jtype == "revolute" else "N", "basis": fbasis},
            "damping": {"value": damping, "basis": "estimate"},
            "body": {"box_centre": b_c.tolist(), "size": b_size.tolist(), "open_face": f"{'xyz'[open_ax]}{'-' if open_sgn < 0 else '+'}",
                     "open_face_normal_world": open_normal_w.tolist(), "open_face_rule": face_rule,
                     "opening_direction_world": d_open.tolist(),
                     "wall_m": wall, "static_cluster": clus},
            "not_modelled": ["latches / magnets / gaskets", "contact materials (ManiSkill default)"],
        },
        "gravity_load": {"min": float(gload.min()), "max": float(gload.max()), "unit": "N·m" if jtype == "revolute" else "N"},
    }
    rep = json.loads(json.dumps(rep, default=float))
    (out / "physics.yaml").write_text("# GENERATED by parttwin build-object\n" + yaml.safe_dump(rep, sort_keys=False))
    return rep
