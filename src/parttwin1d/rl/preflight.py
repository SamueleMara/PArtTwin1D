"""Asset-authority preflight: ``asset_manifest.json`` + a human-readable report (fail closed).

Checks (each failure is a *problem*; problems block every run, publication problems block publication runs):

* the authoritative asset folder (``--asset-root`` / ``$PARTTWIN_FRIDGE_ASSET``): files present, SHA256 equal to
  the task's expected hashes;
* the simulation URDF (twin config) against the asset: joint type/axis frame, identified J (from the moving
  link's inertial about the hinge axis) and c (URDF damping) equal to STATUS.json's estimate, Td = 0; the
  Gaussian PLYs the twin config renders byte-identical to the asset's; the generator record's input hashes;
* stop mapping: q_closed = URDF lower stop, q_open_reference inside the limits; valid inertials;
* publication mode: the asset labelled PHYSICAL_TWIN and both DR configs ``publication_ready`` (identification
  uncertainty + independent broad prior); otherwise only explicitly labelled development runs are allowed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_asset_root(arg) -> Path:
    root = arg or os.environ.get("PARTTWIN_FRIDGE_ASSET")
    if not root:
        raise SystemExit("asset root missing: pass --asset-root or set PARTTWIN_FRIDGE_ASSET (no auto-discovery)")
    p = Path(root).expanduser().resolve()
    if not p.is_dir():
        raise SystemExit(f"asset root {p} is not a directory")
    return p


def _urdf_joint_and_inertial(urdf, joint, moving):
    from scipy.spatial.transform import Rotation

    r = ET.parse(str(urdf)).getroot()
    j = next(x for x in r.findall("joint") if x.get("name") == joint)
    lim = j.find("limit")
    dyn = j.find("dynamics")
    link = next(x for x in r.findall("link") if x.get("name") == moving)
    ine = link.find("inertial")
    m = float(ine.find("mass").get("value"))
    I = ine.find("inertia").attrib
    It = np.array([[float(I["ixx"]), float(I["ixy"]), float(I["ixz"])], [float(I["ixy"]), float(I["iyy"]), float(I["iyz"])],
                   [float(I["ixz"]), float(I["iyz"]), float(I["izz"])]])
    o = ine.find("origin")
    com = np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()])
    rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    R = Rotation.from_euler("xyz", rpy).as_matrix()
    axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
    axis = axis / np.linalg.norm(axis)
    I_link = R @ It @ R.T + m * (com @ com * np.eye(3) - np.outer(com, com))
    ev = np.linalg.eigvalsh(R @ It @ R.T)
    return {"type": j.get("type"), "lower": float(lim.get("lower")), "upper": float(lim.get("upper")),
            "damping": float(dyn.get("damping", 0)) if dyn is not None else 0.0,
            "friction": float(dyn.get("friction", 0)) if dyn is not None else 0.0, "mass": m, "com": com.tolist(),
            "principal": ev.tolist(), "J_axis": float(axis @ I_link @ axis), "axis": axis.tolist()}


def asset_manifest(task: dict, asset_root, dr_cfgs: dict | None = None, publication: bool = False) -> tuple[dict, list, list]:
    """Returns (manifest, problems, publication_problems)."""
    from ..config import load_config

    root = resolve_asset_root(asset_root)
    problems, pub = [], []
    files = {}
    for rel, exp in task["asset"]["expected_sha256"].items():
        p = root / rel
        if not p.is_file():
            problems.append(f"asset file missing: {p}")
            continue
        h = sha256(p)
        files[rel] = {"path": str(p), "sha256": h, "expected": exp, "ok": h == exp}
        if h != exp:
            problems.append(f"{rel}: sha256 {h[:12]} != expected {exp[:12]}")
    status_p = root / "STATUS.json"
    status = json.loads(status_p.read_text()) if status_p.is_file() else {}
    if not status:
        problems.append(f"{status_p} missing: no identification provenance")
    est = status.get("estimate", {})
    labels = status.get("labels", {})
    twin = load_config(task["twin_config"])
    sim = _urdf_joint_and_inertial(twin.urdf, task["joint"], task["moving_link"])
    files["sim_urdf"] = {"path": str(twin.urdf), "sha256": sha256(twin.urdf)}
    # identified values vs the sim URDF (contradictions are errors, never silently resolved)
    ident = {"J": est.get("M"), "c": est.get("c"), "friction": est.get("Td")}
    for k, simv in (("J", sim["J_axis"]), ("c", sim["damping"]), ("friction", sim["friction"])):
        iv = ident[k]
        if iv is None:
            problems.append(f"STATUS.json estimate lacks {k}")
        elif not math.isclose(iv, simv, rel_tol=1e-6, abs_tol=1e-9):
            problems.append(f"contradictory {k}: identified {iv} vs sim URDF {simv}")
    if est.get("joint_type") and est["joint_type"] != sim["type"]:
        problems.append(f"joint type {est['joint_type']} (asset) vs {sim['type']} (sim URDF)")
    # rendered PLYs = asset Gaussians
    bind = {b.link: b for b in twin.links}
    for link, rel in ((task["static_link"], "gaussians/static_canonical.ply"),
                      (task["moving_link"], "gaussians/moving_canonical.ply")):
        h = sha256(bind[link].ply)
        files[f"rendered:{link}"] = {"path": str(bind[link].ply), "sha256": h}
        if rel in files and h != files[rel]["sha256"]:
            problems.append(f"{link}: rendered PLY differs from the asset's {rel}")
    rec_p = Path(task["asset"]["sim_model_record"])
    record = yaml.safe_load(rec_p.read_text()) if rec_p.is_file() else {}
    if not record:
        problems.append(f"generator record {rec_p} missing")
    else:
        if record.get("hashes", {}).get("model.urdf") != files.get("model.urdf", {}).get("sha256"):
            problems.append("generator record was built from a different asset model.urdf")
    # stops
    if not math.isclose(task["q_closed"], sim["lower"], abs_tol=1e-6):
        problems.append(f"q_closed {task['q_closed']} != URDF lower stop {sim['lower']}")
    if not sim["lower"] <= task["q_open_reference"] <= sim["upper"]:
        problems.append("q_open_reference outside the joint limits")
    p = np.asarray(sim["principal"])
    if not (sim["mass"] > 0 and (p > 0).all() and all(2 * p[i] <= p.sum() * (1 + 1e-9) for i in range(3))):
        problems.append(f"moving link inertial not realizable: mass {sim['mass']}, principal {p}")
    # publication gate
    if not labels.get("PHYSICAL_TWIN", False):
        pub.append("asset labelled FIT_TO_DEMONSTRATION / not PHYSICAL_TWIN")
    for name, d in (dr_cfgs or {}).items():
        if not d.get("publication_ready", False):
            pub.append(f"{name}: publication_ready false (no identification confidence region / independent broad prior)")
    from ..rendering.cropped_camera import CropSpec

    crops = CropSpec.views_from_task(task)
    crop = crops[0]

    def _cam_json(cr):
        c = next(x for x in twin.cameras if x.name == cr.camera)
        return {"name": c.name, "calibrated_resolution": [c.width, c.height], "K": np.asarray(c.K).tolist(),
                "T_world_camera": np.asarray(c.T_world_camera).tolist(), "crop": cr.to_json(),
                "K_crop": cr.K_crop(c.K).tolist()}
    manifest = {
        "asset_id": status.get("schema", "?") + ":" + Path(root).parent.name + "/" + Path(root).name,
        "asset_root": str(root), "files": files,
        "links": {"static": task["static_link"], "moving": task["moving_link"], "fixed_root": True},
        "joint": {"name": task["joint"], "type": sim["type"], "axis_joint_frame": sim["axis"],
                  "limits_rad": [sim["lower"], sim["upper"]], "q_closed": task["q_closed"],
                  "q_open_reference": task["q_open_reference"]},
        "physics": {
            "J_axis_kg_m2": {"value": sim["J_axis"], "status": "identified", "source": "STATUS.json estimate.M"},
            "damping_N_m_s_rad": {"value": sim["damping"], "status": "identified", "source": "STATUS.json estimate.c"},
            "coulomb_friction_N_m": {"value": sim["friction"], "status": "identified (Td = 0)"},
            "door_mass_kg": {"value": sim["mass"], "status": "placeholder (COM on the hinge axis: no effect on the joint)"},
            "door_com_link_m": {"value": sim["com"], "status": "assumed (on the axis)"},
            "door_principal_inertia": {"value": sim["principal"], "status": "assumed completion (J/2, J/2, J)"},
            "gravity": {"value": "on; zero torque (COM on axis)", "status": "identification used gravity zero"},
            "stops": {"value": [sim["lower"], sim["upper"]], "status": "lower = identified closed plateau, upper = assumed 110 deg"},
            "collision": {"status": "assumed OBBs (examples/real/red_fridge_estimated/make_model.py)"},
            "labels": labels, "fit": {"method": est.get("method"), "rmse_over_sigma": est.get("physx_rmse_over_sigma")},
        },
        "camera": _cam_json(crop),
        "policy_cameras": [_cam_json(cr) for cr in crops],
        "robot": {"uid": twin.robot.uid, "initial_qpos": list(twin.robot.initial_qpos),
                  "tcp_offset_m": 0.1876174, "tool": "pointed penholder (STL collision, convex hull in PhysX)"},
        "frames": "world = robot base_link = fridge static_link (identity root and base poses)",
        "publication_mode": publication, "problems": problems, "publication_problems": pub,
    }
    return manifest, problems, pub


def report_md(m: dict, extra: dict | None = None) -> str:
    L = ["# Red-fridge RL preflight", "", f"asset: `{m['asset_root']}`", ""]
    L += ["## Files", "", "| file | sha256 | expected ok |", "|---|---|---|"]
    for k, v in m["files"].items():
        L.append(f"| {k} | `{v['sha256'][:16]}` | {v.get('ok', '-')} |")
    L += ["", "## Physical parameters", "", "| quantity | value | status |", "|---|---|---|"]
    for k, v in m["physics"].items():
        if isinstance(v, dict) and "value" in v:
            L.append(f"| {k} | {v['value']} | {v.get('status', '')} |")
    L += ["", f"labels: {m['physics']['labels']}; fit {m['physics']['fit']}", "", "## Problems", ""]
    L += [f"- {p}" for p in m["problems"]] or ["- none"]
    L += ["", "## Publication gate", ""] + ([f"- BLOCKED: {p}" for p in m["publication_problems"]] or ["- passes"])
    if extra:
        L += ["", "## Task validation", "", "```json", json.dumps(extra, indent=1, default=str), "```"]
    return "\n".join(L) + "\n"
