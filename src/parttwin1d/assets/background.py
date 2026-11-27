"""Static Gaussian background (empty room) placed in a real dataset's world.

The background is a 3DGS of one snapshot taken with two of the rig cameras. Its world is
robot base_link through *that* snapshot's calibration; every dataset episode has its own
camera-to-base calibration (e.g. the final_* episodes carry an operator-applied base
registration G). Since the cameras are the physical link between the two, the background
is placed through a camera both share (``camera_map``: the capture's names differ from the
rig's): ``T_world_bg = T_world_rigcam(anchor) @ inv(T_bg_cam(anchor))``. If the rig's
anchor camera was physically moved (relative pose to the other shared camera changed),
that link is broken and the placement falls back to identity (both frames base_link),
flagged ``base_link_identity_fallback``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class BackgroundSpec:
    source: Path
    asset_dir: Path
    ply: Path
    cameras: dict            # background capture camera name -> OpenCV c2w (4x4)
    camera_map: dict         # background capture name -> rig camera name
    anchor: str              # rig camera name
    moved_t: float
    moved_r_deg: float


def load_background_spec(path) -> BackgroundSpec:
    path = Path(path).resolve()
    d = yaml.safe_load(path.read_text())
    asset = (path.parent / d["asset_dir"]).resolve()
    ply = asset / d["ply"]
    if not ply.is_file():
        raise FileNotFoundError(f"background PLY missing: {ply}")
    cams = {}
    for c in json.loads((asset / d["cameras_json"]).read_text()):
        T = np.eye(4)
        T[:3, :3] = np.asarray(c["rotation"], np.float64)  # Graphdeco cameras.json: c2w rotation
        T[:3, 3] = np.asarray(c["position"], np.float64)   # camera centre
        cams[c["img_name"].split("/")[0]] = T
    cmap = {str(k): str(v) for k, v in d["camera_map"].items()}
    missing = set(cmap) - set(cams)
    if missing:
        raise ValueError(f"{path}: camera_map names {sorted(missing)} not in {sorted(cams)}")
    if d["anchor"] not in cmap.values():
        raise ValueError(f"{path}: anchor {d['anchor']!r} is not a mapped rig camera")
    th = d.get("moved_camera_threshold", {})
    return BackgroundSpec(path, asset, ply, cams, cmap, d["anchor"], float(th.get("translation_m", 0.05)),
                          float(th.get("rotation_deg", 3.0)))


def _rot_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def place_background(spec: BackgroundSpec, rig_cameras: dict) -> tuple[np.ndarray, dict]:
    """T_world_bg for a rig ({rig camera name: OpenCV c2w in the episode world}) + report."""
    inv_map = {v: k for k, v in spec.camera_map.items()}
    a_rig = spec.anchor
    if a_rig not in rig_cameras:
        raise ValueError(f"rig has no anchor camera {a_rig!r} (has {sorted(rig_cameras)})")
    T_anchor = np.asarray(rig_cameras[a_rig]) @ np.linalg.inv(spec.cameras[inv_map[a_rig]])
    rep = {"anchor": a_rig, "background_name_of_anchor": inv_map[a_rig], "camera_map": dict(spec.camera_map),
           "checks": {}}
    moved = False
    for bg_name, rig_name in spec.camera_map.items():
        if rig_name == a_rig or rig_name not in rig_cameras:
            continue
        # does this camera agree with the anchor placement? (relative rig geometry unchanged)
        T_other = np.asarray(rig_cameras[rig_name]) @ np.linalg.inv(spec.cameras[bg_name])
        rel_bg = np.linalg.inv(spec.cameras[inv_map[a_rig]]) @ spec.cameras[bg_name]
        rel_rig = np.linalg.inv(np.asarray(rig_cameras[a_rig])) @ np.asarray(rig_cameras[rig_name])
        dd = np.linalg.inv(rel_bg) @ rel_rig
        chk = {"camera_position_change_m": float(np.linalg.norm(dd[:3, 3])), "camera_rotation_change_deg": _rot_deg(dd[:3, :3]),
               "placement_disagreement_m": float(np.linalg.norm((np.linalg.inv(T_anchor) @ T_other)[:3, 3])),
               "placement_disagreement_deg": _rot_deg((np.linalg.inv(T_anchor) @ T_other)[:3, :3])}
        rep["checks"][rig_name] = chk
        if chk["camera_position_change_m"] > spec.moved_t or chk["camera_rotation_change_deg"] > spec.moved_r_deg:
            moved = True
    if moved:
        rep["method"] = "base_link_identity_fallback"
        rep["warning"] = ("rig cameras were moved relative to the background capture: placement through the "
                          "anchor camera is invalid; using identity (both frames robot base_link via their own, "
                          "independent calibrations)")
        T = np.eye(4)
    else:
        rep["method"] = "camera_anchor"
        T = T_anchor
    rep["T_world_bg_translation_m"] = T[:3, 3].tolist()
    rep["T_world_bg_rotation_deg"] = _rot_deg(T[:3, :3])
    return T, rep


def ply_sha256(spec: BackgroundSpec) -> str:
    h = hashlib.sha256()
    with open(spec.ply, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ vertical grounding
def object_support_face(urdf_path, T_world_root=np.eye(4)) -> dict:
    """Planar lower face of the lowest root-link collision box, in the world.

    The object's lower surface as the simulator knows it (the collision geometry is fitted to
    the object's splats), i.e. where it rests on the table.
    """
    import itertools
    import xml.etree.ElementTree as ET

    from scipy.spatial.transform import Rotation

    root = ET.parse(urdf_path).getroot()
    children = {j.find("child").get("link") for j in root.findall("joint")}
    base = [lk for lk in root.findall("link") if lk.get("name") not in children]
    if len(base) != 1:
        raise ValueError(f"{urdf_path}: expected one root link, got {[b.get('name') for b in base]}")
    boxes = []
    T = np.asarray(T_world_root, np.float64)
    for col in base[0].findall("collision"):
        box = col.find("geometry/box")
        if box is None:
            continue
        o = col.find("origin")
        xyz = np.array((o.get("xyz") if o is not None else "0 0 0").split(), float)
        rpy = np.array(((o.get("rpy") if o is not None else None) or "0 0 0").split(), float)
        R = Rotation.from_euler("xyz", rpy).as_matrix()
        size = np.array(box.get("size").split(), float)
        boxes.append((col.get("name"), T[:3, :3] @ xyz + T[:3, 3], T[:3, :3] @ R, size))
    if not boxes:
        raise ValueError(f"{urdf_path}: root link has no box collision geometry")
    name, centre, R, size = min(boxes, key=lambda box: box[1][2])
    axis = int(np.argmax(np.abs(R[2])))
    normal = R[:, axis] * np.sign(R[2, axis])
    if normal[2] < 0.95:
        raise ValueError(f"{urdf_path}: lowest collision box has no near-horizontal support face")
    centre = centre - normal * size[axis] / 2
    tangent = [i for i in range(3) if i != axis]
    corners = np.array([centre + sum((R[:, i] * size[i] * s for i, s in zip(tangent, signs)), np.zeros(3))
                        for signs in itertools.product((-0.5, 0.5), repeat=2)])
    return {"collision": name, "point": centre.tolist(), "normal": normal.tolist(), "corners": corners.tolist(),
            "basis": "URDF collision face fitted to reconstructed object; not independently surveyed"}


def object_support_point(urdf_path, T_world_root=np.eye(4)) -> np.ndarray:
    return np.asarray(object_support_face(urdf_path, T_world_root)["point"])


def table_height(ply, T_world_bg, xy, radius: float = 0.30, thr: float = 0.004, seed: int = 0,
                 z_range=None) -> dict:
    """Height of the background's (near-horizontal) table plane at ``xy`` (RANSAC on opaque Gaussians)."""
    from .gaussian_ply import load_gaussian_ply

    g = load_gaussian_ply(ply)
    T = np.asarray(T_world_bg, np.float64)
    P = np.asarray(g.means, np.float64)[np.asarray(g.opacities).reshape(-1) > 0.5] @ T[:3, :3].T + T[:3, 3]
    P = P[np.linalg.norm(P[:, :2] - np.asarray(xy)[None], axis=1) < radius]
    if z_range is not None:
        P = P[(P[:, 2] >= z_range[0]) & (P[:, 2] <= z_range[1])]
    if len(P) < 100:
        raise ValueError(f"background has only {len(P)} Gaussians within {radius} m of {xy}")
    rng = np.random.default_rng(seed)
    best, nbest = None, 0
    for _ in range(4000):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        if abs(n[2]) < 0.95:  # table: within ~18 deg of horizontal
            continue
        inl = np.abs((P - s[0]) @ n) < thr
        if inl.sum() > nbest:
            best, nbest = inl, int(inl.sum())
    if best is None or nbest < 30:
        raise ValueError("No sufficiently supported near-horizontal table plane")
    Q = P[best]
    c = Q.mean(0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][2]
    n = n * np.sign(n[2])
    z = c[2] - (n[0] * (xy[0] - c[0]) + n[1] * (xy[1] - c[1])) / n[2]
    return {"z": float(z), "normal": n.tolist(), "tilt_deg": float(np.degrees(np.arccos(n[2]))),
            "inlier_fraction": nbest / len(P), "points": int(len(P)), "plane_point": c.tolist(),
            "fit_abs_residual_p95_m": float(np.percentile(np.abs((Q - c) @ n), 95))}


def ground_on_object(ply, T_world_bg, urdf_path, T_world_root=np.eye(4)) -> tuple[np.ndarray, dict]:
    """Move only the background so its fitted table and the fixed object's floor are coplanar."""
    from scipy.spatial.transform import Rotation

    face = object_support_face(urdf_path, T_world_root)
    sp = np.asarray(face["point"])
    target_normal = np.asarray(face["normal"])
    # A nearby wall patch above the fridge must not become its supporting table.
    tb = table_height(ply, T_world_bg, sp[:2], radius=0.5, z_range=(sp[2] - 0.15, sp[2] + 0.15))
    if abs(tb["z"] - sp[2]) > 0.15:
        raise ValueError("Table/floor discrepancy exceeds 15 cm; inspect the plane match")
    source_point = np.array([sp[0], sp[1], tb["z"]])
    source_normal = np.asarray(tb["normal"])
    rotation = Rotation.align_vectors(target_normal[None], source_normal[None])[0]
    D = np.eye(4)
    D[:3, :3] = rotation.as_matrix()
    D[:3, 3] = sp - D[:3, :3] @ source_point
    T = D @ np.asarray(T_world_bg, np.float64)
    after = table_height(ply, T, sp[:2], radius=0.5, z_range=(sp[2] - 0.15, sp[2] + 0.15))
    refit_angle = float(np.degrees(np.arccos(np.clip(np.asarray(after["normal"]) @ target_normal, -1, 1))))
    if abs(after["z"] - sp[2]) > 0.005 or refit_angle > 1.0:
        raise ValueError("Grounded table refit disagrees with the fridge floor by more than 5 mm or 1 degree")
    aligned_normal = D[:3, :3] @ source_normal
    aligned_point = D[:3, :3] @ source_point + D[:3, 3]
    distances = (np.asarray(face["corners"]) - aligned_point) @ aligned_normal
    return T, {"method": "fixed_object_floor_plane_background_rigid_alignment", "object_support_point": sp.tolist(),
               "object_support_face": face, "table_before": tb, "dz_m": float(sp[2] - tb["z"]),
               "rotation_deg": float(np.degrees(rotation.magnitude())), "T_world_correction": D.tolist(),
               "table_after_z": after["z"], "table_after": after, "residual_m": float(after["z"] - sp[2]),
               "table_refit_normal_error_deg": refit_angle,
               "aligned_plane_max_corner_distance_m": float(np.max(np.abs(distances))),
               "aligned_plane_normal_error_deg": float(np.degrees(np.arccos(np.clip(aligned_normal @ target_normal, -1, 1)))),
               "object_robot_cameras_unchanged": True}
