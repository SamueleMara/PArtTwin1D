"""Real-object URDF dynamics + USD export.

``apply_dynamics``: set mass / inertia / joint friction / damping of ``model.urdf`` from examples/real/dynamics.yaml
(kinematics, limits and collisions unchanged; idempotent) and record them in the model's physics.yaml.

``write_usd``: the URDF + the 3DGS bindings of a parttwin config as OpenUSD (UsdPhysics), with
sim_export/_usd_writer.py run in-process (needs ``pip install usd-core``). Limits in deg (revolute), the passive
damping as a zero-stiffness drive; Coulomb friction is not a PhysX parameter, it is recorded as metadata.

``bundle``: make the model folder self-contained -- visual/{static,moving}.ply (3DGS, copied bit-identical),
joint_trajectory.csv (the demo), object.yaml (parttwin object config: URDF + PLY bindings + initial q).
"""
from __future__ import annotations

import hashlib
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

GRAVITY = (0.0, 0.0, -9.81)


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def quat_wxyz(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    q = np.array([w, x, y, z])
    return (q / np.linalg.norm(q)).tolist()


def origin_T(el):
    o = el.find("origin") if el is not None else None
    T = np.eye(4)
    if o is not None:
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        T[:3, :3] = rpy_to_R(*[float(v) for v in o.get("rpy", "0 0 0").split()])
    return T


_IK = {"ixx": (0, 0), "iyy": (1, 1), "izz": (2, 2), "ixy": (0, 1), "ixz": (0, 2), "iyz": (1, 2)}


def _inertia(el):
    i = el.find("inertia")
    I = np.zeros((3, 3))
    for k, (r, c) in _IK.items():
        I[r, c] = I[c, r] = float(i.get(k, 0))
    return I


def _the_joint(robot):
    js = [j for j in robot.findall("joint") if j.get("type") in ("revolute", "prismatic")]
    if len(js) != 1:
        raise ValueError(f"expected one revolute/prismatic joint, found {len(js)}")
    return js[0]


def _link(robot, name):
    return next(lk for lk in robot.findall("link") if lk.get("name") == name)


def com_lever(robot) -> float:
    """Distance of the moving link's COM from the joint axis (axis = child-link +Z through its origin)."""
    j = _the_joint(robot)
    c = origin_T(_link(robot, j.find("child").get("link")).find("inertial"))[:3, 3]
    return float(math.hypot(c[0], c[1]))


def apply_dynamics(model_dir, spec: dict, source: str = "") -> dict:
    model_dir = Path(model_dir)
    urdf = model_dir / "model.urdf"
    text = urdf.read_text()
    tree = ET.ElementTree(ET.fromstring(text))
    robot = tree.getroot()
    j = _the_joint(robot)
    rev = j.get("type") == "revolute"
    links = {"static_mass_kg": j.find("parent").get("link"), "moving_mass_kg": j.find("child").get("link")}
    masses = {}
    for key, lk in links.items():
        ine = _link(robot, lk).find("inertial")
        m_old = float(ine.find("mass").get("value"))
        m = float(spec[key])
        ine.find("mass").set("value", f"{m:.6g}")
        I = _inertia(ine) * (m / m_old)
        for k, (r, c) in _IK.items():
            ine.find("inertia").set(k, f"{I[r, c]:.6g}")
        masses[lk] = {"kg": m, "was_kg": m_old}
    r = com_lever(robot) if rev else 1.0
    out = {}
    for q, power in (("friction", 1), ("damping", 2)):
        s = spec[q]
        v = float(s["value"]) * (r ** power if s["at"] == "part" and rev else 1.0)
        out[q] = v
    dyn = j.find("dynamics")
    was = {k: float(dyn.get(k, 0)) for k in ("friction", "damping")}
    dyn.set("damping", f"{out['damping']:.6g}")
    dyn.set("friction", f"{out['friction']:.6g}")
    head = text[:text.index("<robot")]                     # keep the XML declaration + provenance comment
    ET.indent(tree, "  ")
    urdf.write_text(head + ET.tostring(robot, encoding="unicode") + "\n")

    ju = ("N m", "N m s/rad") if rev else ("N", "N s/m")
    rec = {"source": source, "object": spec.get("object"), "overrides": "assumptions.{moving_mass_kg, friction, "
           "damping} and the mass/inertia of both links (inertia rescaled with the mass)",
           "masses": masses, "mass_basis": spec.get("mass_basis"), "lever_m": round(r, 4) if rev else None,
           "joint_friction": {"value": round(out["friction"], 6), "unit": ju[0], "was": was["friction"],
                              "input": spec["friction"]},
           "joint_damping": {"value": round(out["damping"], 6), "unit": ju[1], "was": was["damping"],
                             "input": spec["damping"]}}
    ph = model_dir / "physics.yaml"
    d = yaml.safe_load(ph.read_text()) if ph.is_file() else {}
    d["dynamics"] = rec
    ph.write_text(("# GENERATED: see the producer named in the header of model.urdf; `dynamics` from "
                   "examples/real/dynamics.yaml\n") + yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=110))
    return rec


def gravity_torque(robot, q) -> float:
    """Generalised gravity force on the joint at q (world = static link frame, gravity -Z)."""
    j = _the_joint(robot)
    ml = _link(robot, j.find("child").get("link"))
    m = float(ml.find("inertial/mass").get("value"))
    O = origin_T(j)
    c = np.r_[origin_T(ml.find("inertial"))[:3, 3], 1.0]
    g = m * np.array(GRAVITY)
    if j.get("type") == "prismatic":
        return float(O[:3, 2] @ g)
    Rz = np.eye(4)
    Rz[:2, :2] = [[math.cos(q), -math.sin(q)], [math.sin(q), math.cos(q)]]
    p = (O @ Rz @ c)[:3]
    return float(O[:3, 2] @ np.cross(p - O[:3, 3], g))


def _box_mesh(T, size):
    h = np.asarray(size, float) / 2
    v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * h
    f = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    return ((T[:3, :3] @ v.T).T + T[:3, 3]).tolist(), f


def usd_payload(urdf, links_cfg: dict, T_world_root, name: str | None = None, object_gravity: bool = True) -> dict:
    robot = ET.parse(urdf).getroot()
    j = _the_joint(robot)
    if [float(v) for v in j.find("axis").get("xyz").split()] != [0.0, 0.0, 1.0]:
        raise ValueError("USD export expects the joint axis to be the joint frame's +Z")
    rev = j.get("type") == "revolute"
    k = 180.0 / math.pi if rev else 1.0
    O = origin_T(j)
    parent, child = j.find("parent").get("link"), j.find("child").get("link")
    if (parent, child) != ("static_link", "moving_link"):
        raise ValueError(f"USD writer expects static_link -> moving_link, got {parent} -> {child}")
    links = []
    for lk, T in (("static_link", np.eye(4)), ("moving_link", O)):
        el = _link(robot, lk)
        ine = el.find("inertial")
        Ti = origin_T(ine)
        w, V = np.linalg.eigh(Ti[:3, :3] @ _inertia(ine) @ Ti[:3, :3].T)
        if np.linalg.det(V) < 0:
            V[:, 2] *= -1
        cols = []
        for c in el.findall("collision"):
            b = c.find("geometry/box")
            if b is None:
                raise ValueError(f"{lk}: only box collisions are exported")
            v, f = _box_mesh(origin_T(c), [float(s) for s in b.get("size").split()])
            cols.append({"obj": "", "vertices": v, "faces": f})
        links.append({"name": lk, "T_root_link": T.tolist(), "mass": float(ine.find("mass").get("value")),
                      "com": Ti[:3, 3].tolist(), "diagonal_inertia": w.tolist(), "principal_axes_wxyz": quat_wxyz(V),
                      "ply": str(links_cfg[lk]["ply"]), "T_link_ply": np.asarray(links_cfg[lk]["T_link_ply"]).tolist(),
                      "collision": cols, "disable_gravity": not object_gravity})
    lim, dyn = j.find("limit"), j.find("dynamics")
    damping, friction = float(dyn.get("damping", 0)), float(dyn.get("friction", 0))
    joint = {"name": j.get("name"), "type": j.get("type"), "localPos0": O[:3, 3].tolist(),
             "localRot0_wxyz": quat_wxyz(O[:3, :3]), "localPos1": [0.0, 0.0, 0.0], "localRot1_wxyz": [1.0, 0, 0, 0],
             "effort": float(lim.get("effort")), "armature": None, "lower_usd": float(lim.get("lower")) * k,
             "upper_usd": float(lim.get("upper")) * k, "damping_usd": damping / k,
             "max_velocity_usd": float(lim.get("velocity")) * k, "drive_token": "angular" if rev else "linear"}
    T_w = np.asarray(T_world_root, float)
    name = name or robot.get("name")
    return {"name": name, "T_world_root": T_w.tolist(), "T_world_root_quat_wxyz": quat_wxyz(T_w[:3, :3]),
            "gravity": list(GRAVITY), "contact": None, "links": links, "joint": joint,
            "doc": f"{name}: articulated 3DGS object; visuals are Graphdeco 3DGS PLYs (rigeuler:visualPly) rendered "
                   "from live link poses with T_W_P = T_W_L @ rigeuler:T_link_ply. Physics: see physics.yaml.",
            "root_metadata": {
                "urdf": {"type": "asset", "value": f"./{Path(urdf).name}"},
                "objectYaml": {"type": "asset", "value": "./object.yaml"},
                "physicsProvenance": {"type": "asset", "value": "./physics.yaml"},
                "jointTrajectory": {"type": "asset", "value": "./joint_trajectory.csv"},
                "requiresGaussianRenderer": {"type": "bool", "value": True},
                "qUnits": {"type": "string", "value": "rad" if rev else "m"},
                "limitUnits": {"type": "string", "value": "deg" if rev else "m"},
                "jointCoulombFriction": {"type": "string", "value": f"{friction:g} {'N m' if rev else 'N'} (URDF "
                                         "<dynamics friction>; not a PhysX joint parameter)"}}}


def write_usd(payload: dict, out_path) -> dict:
    from .sim_export import _usd_writer as W

    out_path = Path(out_path)
    out_path.unlink(missing_ok=True)                       # Usd.Stage.CreateNew refuses an existing layer
    W.write(payload, str(out_path))
    return W.read(str(out_path))


PLY_NAME = {"static_link": "visual/static.ply", "moving_link": "visual/moving.ply"}


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bundle(model_dir, cfg: dict, cfg_dir) -> dict:
    """Copy the 3DGS PLYs + demo trajectory into ``model_dir`` and write object.yaml; returns the relative links."""
    model_dir, cfg_dir = Path(model_dir), Path(cfg_dir)
    (model_dir / "visual").mkdir(exist_ok=True)
    links = {}
    for lk, b in cfg["links"].items():
        src = (cfg_dir / b["ply"]).resolve()
        dst = model_dir / PLY_NAME[lk]
        if dst.resolve() != src and (not dst.is_file() or _sha(dst) != _sha(src)):
            shutil.copy2(src, dst)
        links[lk] = {"ply": PLY_NAME[lk], "T_link_ply": b["T_link_ply"]}
    ph = yaml.safe_load((model_dir / "physics.yaml").read_text())
    traj = Path(ph["asset"]) / "joint_trajectory.csv" if ph.get("asset") else None   # else written by the generator
    if traj is not None and traj.is_file():
        shutil.copy2(traj, model_dir / "joint_trajectory.csv")
    robot = ET.parse(model_dir / "model.urdf").getroot()
    obj = {"schema_version": 1, "object_name": robot.get("name"),
           "notes": "self-contained real object: URDF (estimated physics, physics.yaml) + 3DGS visuals; "
                    "world = robot base_link of the dataset rig",
           "urdf": "model.urdf", "fixed_base": True,
           "T_world_root": cfg.get("T_world_root", np.eye(4).tolist()), "links": links,
           "initial_q": cfg.get("initial_q", {})}
    if not ((cfg.get("sim") or {}).get("object_gravity", True)):
        obj["sim"] = {"object_gravity": False}
    (model_dir / "object.yaml").write_text("# GENERATED by parttwin export-object\n"
                                           + yaml.safe_dump(obj, sort_keys=False, default_flow_style=None))
    return links
