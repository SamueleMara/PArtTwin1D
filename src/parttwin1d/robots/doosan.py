"""Doosan M0609 (+ calibrated real tool) as a ManiSkill agent.

Kinematics, inertials and meshes come unchanged from the official description,
``third_party/doosan-robot2`` (DoosanRobotics/doosan-robot2 @ 243af5d, Apache-2.0,
``dsr_description2/urdf/m0609.white.urdf``). At import a derived URDF is written
to ``~/.cache/parttwin1d/robots/`` with

* ``package://dsr_description2/`` mesh URIs resolved to the submodule,
* ``<dynamics>`` tags without ``damping`` get the URDF default ``damping="0"``
  written explicitly (SAPIEN 3.0.3 loader crashes on the missing attribute),
* ``ee``  : fixed to ``link_6`` with identity — the frame of the real robot's
  recorded Cartesian EE pose. Real-data assumption (tool registry): "the bare
  contact reference coincides with the link_6 origin; not independently established".
* ``tcp`` : fixed to ``ee`` with the calibrated ``T_ee_tcp`` of the real tool
  (``real_robot_tools.json``: pointed_tip +0.1876174 m, bare_force_sensor
  +0.03487365 m, both along EE +Z, TCP axes = EE axes). Only the length is
  calibrated; the tool geometry is approximate: pointed_tip = the black pen holder
  (``assets/Universal Robots Penholder - 6381324/files/penholder_Chamfer003.stl``,
  Thingiverse 6381324) with its tip (centre of the tube end) on the TCP, plus a black
  cylinder of the holder's flange radius filling the gap between the flange and the
  holder base; without the STL, a thin cylinder. Tip sphere = TCP marker.

Registered agent uids: ``doosan_m0609`` (bare flange), ``doosan_m0609_pointed_tip``,
``doosan_m0609_bare_force_sensor``. Controllers: ``pd_joint_pos`` (interactive), ``pd_joint_pos_vel`` (RL velocity mode),
``pd_joint_delta_pos``, ``pd_ee_pose`` (absolute EE pose = recorded position +
rotation vector of frame ``ee`` in ``base_link``; IK via ManiSkill/pytorch_kinematics),
``pd_ee_delta_pose``.

Not modelled: the Inspire RH56 hand named in the recordings' robot tag — every
``final_*`` recording uses the pointed tip.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
DSR = REPO / "third_party" / "doosan-robot2" / "dsr_description2"
UPSTREAM_URDF = DSR / "urdf" / "m0609.white.urdf"

# Calibrated real tools (copied from Joint3DGS/Sapien/configs/real_robot_tools.json,
# registry sha256 1b86b943…0987; "User-provided contact calibration").
PENHOLDER_STL = REPO / "assets" / "Universal Robots Penholder - 6381324" / "files" / "penholder_Chamfer003.stl"
TOOLS = {
    None: None,
    "pointed_tip": {"z": 0.1876174, "radius": 0.006, "mesh": PENHOLDER_STL},
    "bare_force_sensor": {"z": 0.03487365, "radius": 0.035},
}
ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]
FORCE_LIMITS = [163.0, 163.0, 96.0, 50.0, 50.0, 50.0]  # URDF <limit effort>
# Doosan home posture (J3 = J5 = 90 deg): arm folded, flange pointing down/forward.
HOME_QPOS = np.array([0.0, 0.0, np.pi / 2, 0.0, np.pi / 2, 0.0])
# "ready": home rotated by joint_1 = pi (faces the -x half of base_link, where every
# real `final_*` recording took place: TCP x in [-0.73, -0.41] m) with the wrist on
# the flipped branch (q4 + pi, -q5, q6 + pi: same flange pose). The flipped branch is
# what the real arm used — `parttwin real-check` on final_red_fridge_episode_000000:
# median |d_real - d_sim| on robot pixels 1.6 cm vs 3.3 cm for the unflipped wrist.
READY_QPOS = np.array([np.pi, 0.0, np.pi / 2, np.pi, -np.pi / 2, np.pi])


def wrap_to_pi(q) -> np.ndarray:
    return (np.asarray(q, np.float64) + np.pi) % (2 * np.pi) - np.pi


def wrist_flip(q) -> np.ndarray:
    """The other wrist branch with the same flange pose: (q4 + pi, -q5, q6 + pi), wrapped."""
    q = np.asarray(q, np.float64).copy()
    q[3], q[4], q[5] = q[3] + np.pi, -q[4], q[5] + np.pi
    q[3], q[5] = wrap_to_pi(q[3]), wrap_to_pi(q[5])
    return q


def _tool_mesh(stl: Path, z_tip: float, out_dir: Path) -> tuple[Path, float, float]:
    """Tool STL (mm, any axis sign) -> ee-frame STL (m): long axis on ee +Z, narrow end's centre at z_tip.

    Returns (path, z of the holder base, base radius)."""
    import trimesh

    m = trimesh.load(stl, force="mesh")
    v = np.asarray(m.vertices, np.float64) * 1e-3
    lo, hi = v.min(0), v.max(0)
    if np.argmax(hi - lo) != 2:
        raise ValueError(f"{stl}: expected the long axis along the STL's z")
    c = 0.5 * (lo[:2] + hi[:2])                      # axis = centre of the xy extent
    r = np.linalg.norm(v[:, :2] - c, axis=1)
    near_lo, near_hi = v[:, 2] < lo[2] + 0.005, v[:, 2] > hi[2] - 0.005
    flip = r[near_lo].max() < r[near_hi].max()       # narrow end (tip) at low z -> flip it to +Z
    R = np.diag([1.0, -1.0, -1.0]) if flip else np.eye(3)
    v = (v - [c[0], c[1], 0.0]) @ R.T
    v[:, 2] += z_tip - v[:, 2].max()
    base_z, base_r = float(v[:, 2].min()), float(np.linalg.norm(v[:, :2], axis=1).max())
    faces = np.asarray(m.faces)[:, ::-1] if np.linalg.det(R) < 0 else np.asarray(m.faces)
    key = hashlib.sha256(stl.read_bytes() + repr(z_tip).encode()).hexdigest()[:12]
    out = out_dir / f"{stl.stem}_{key}.stl"
    if not out.exists():
        trimesh.Trimesh(v, faces, process=False).export(out)
    return out, base_z, base_r


def _tool_xml(tool, out_dir: Path | None = None) -> str:
    xml = ['  <link name="ee"><inertial><mass value="0.001"/><origin xyz="0 0 0"/>'
           '<inertia ixx="1e-7" iyy="1e-7" izz="1e-7" ixy="0" ixz="0" iyz="0"/></inertial></link>',
           '  <joint name="link_6_to_ee" type="fixed"><parent link="link_6"/><child link="ee"/>'
           '<origin xyz="0 0 0" rpy="0 0 0"/></joint>']
    spec = TOOLS[tool]
    z = spec["z"] if spec else 0.0
    if spec:
        r = spec["radius"]
        mesh = spec.get("mesh")
        if mesh is not None and Path(mesh).is_file() and out_dir is not None:
            stl, zb, rb = _tool_mesh(Path(mesh), z, out_dir)
            black = '<material name="tool_black"><color rgba="0.03 0.03 0.03 1"/></material>'
            spacer = (f'<origin xyz="0 0 {zb / 2:.7f}" rpy="0 0 0"/>'
                      f'<geometry><cylinder radius="{rb:.7f}" length="{zb:.7f}"/></geometry>')
            holder = f'<origin xyz="0 0 0" rpy="0 0 0"/><geometry><mesh filename="{stl}"/></geometry>'
            shapes = (f'<visual name="spacer">{spacer}{black}</visual><visual name="penholder">{holder}{black}</visual>'
                      f'<collision name="spacer">{spacer}</collision><collision name="penholder">{holder}</collision>')
        else:
            geo = f'<origin xyz="0 0 {z / 2:.7f}" rpy="0 0 0"/><geometry><cylinder radius="{r}" length="{z:.7f}"/></geometry>'
            shapes = (f'<visual>{geo}<material name="tool_grey"><color rgba="0.35 0.35 0.38 1"/></material></visual>'
                      f'<collision>{geo}</collision>')
        xml += [f'  <link name="tool_{tool}"><inertial><mass value="0.05"/><origin xyz="0 0 {z / 2:.7f}"/>'
                '<inertia ixx="1e-5" iyy="1e-5" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>'
                f'{shapes}</link>',
                f'  <joint name="ee_to_tool" type="fixed"><parent link="ee"/><child link="tool_{tool}"/>'
                '<origin xyz="0 0 0" rpy="0 0 0"/></joint>']
    xml += ['  <link name="tcp"><inertial><mass value="0.001"/><origin xyz="0 0 0"/>'
            '<inertia ixx="1e-7" iyy="1e-7" izz="1e-7" ixy="0" ixz="0" iyz="0"/></inertial>'
            + ('<visual><geometry><sphere radius="0.004"/></geometry>'
               '<material name="tcp_red"><color rgba="0.9 0.1 0.1 1"/></material></visual>' if spec else '')
            + '</link>',
            '  <joint name="ee_to_tcp" type="fixed"><parent link="ee"/><child link="tcp"/>'
            f'<origin xyz="0 0 {z:.7f}" rpy="0 0 0"/></joint>']
    return "\n".join(xml)


def build_urdf(tool=None, cache_dir: Path | None = None) -> Path:
    """Write (idempotently) the derived URDF and return its absolute path."""
    if not UPSTREAM_URDF.is_file():
        raise FileNotFoundError(f"{UPSTREAM_URDF} missing — run: git submodule update --init third_party/doosan-robot2")
    src = UPSTREAM_URDF.read_text()
    if src.count("</robot>") != 1 or "package://dsr_description2/" not in src:
        raise ValueError(f"{UPSTREAM_URDF}: unexpected format (upstream changed?)")
    out_dir = Path(cache_dir or Path.home() / ".cache" / "parttwin1d" / "robots")
    out_dir.mkdir(parents=True, exist_ok=True)
    text = src.replace("package://dsr_description2/", f"{DSR}/").replace("</robot>", _tool_xml(tool, out_dir) + "\n</robot>")
    # Upstream joints declare <dynamics friction="0"/> without damping (valid URDF, default 0);
    # SAPIEN 3.0.3's loader turns the missing value into None and crashes in
    # set_drive_property. Write the URDF default explicitly (no physical change).
    import re

    text = re.sub(r"<dynamics((?:(?!damping=)[^>])*?)/>", r'<dynamics\1 damping="0"/>', text)
    key = hashlib.sha256(text.encode()).hexdigest()[:12]
    out = out_dir / f"m0609_{tool or 'flange'}_{key}.urdf"
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.rename(out)
    return out


def tool_T_ee_tcp(tool) -> np.ndarray:
    T = np.eye(4)
    if TOOLS[tool]:
        T[2, 3] = TOOLS[tool]["z"]
    return T


_REGISTERED = False


def register_agents() -> list[str]:
    """Register the Doosan agents with ManiSkill (idempotent)."""
    global _REGISTERED
    uids = ["doosan_m0609", "doosan_m0609_pointed_tip", "doosan_m0609_bare_force_sensor"]
    if _REGISTERED:
        return uids
    import sapien
    from mani_skill.agents.base_agent import BaseAgent, Keyframe
    from mani_skill.agents.controllers import (PDEEPoseControllerConfig, PDJointPosControllerConfig,
                                               PDJointPosVelControllerConfig)
    from mani_skill.agents.registration import REGISTERED_AGENTS, register_agent
    from mani_skill.utils import sapien_utils

    class _DoosanM0609(BaseAgent):
        arm_joint_names = ARM_JOINTS
        ee_link_name = "ee"   # recorded Cartesian EE frame (pd_ee_pose targets it)
        tcp_link_name = "tcp"
        arm_stiffness = 1e3
        arm_damping = 1e2
        arm_force_limit = FORCE_LIMITS
        keyframes = dict(rest=Keyframe(qpos=HOME_QPOS.copy(), pose=sapien.Pose()),
                         home=Keyframe(qpos=HOME_QPOS.copy(), pose=sapien.Pose()),
                         ready=Keyframe(qpos=READY_QPOS.copy(), pose=sapien.Pose()))

        @property
        def _controller_configs(self):
            kw = dict(stiffness=self.arm_stiffness, damping=self.arm_damping, force_limit=self.arm_force_limit)
            joint_pos = PDJointPosControllerConfig(self.arm_joint_names, lower=None, upper=None,
                                                   normalize_action=False, **kw)
            joint_delta = PDJointPosControllerConfig(self.arm_joint_names, lower=-0.1, upper=0.1, use_delta=True, **kw)
            ee_pose = PDEEPoseControllerConfig(joint_names=self.arm_joint_names, pos_lower=-2.0, pos_upper=2.0,
                                               ee_link=self.ee_link_name, urdf_path=self.urdf_path, use_delta=False,
                                               normalize_action=False, **kw)
            ee_delta = PDEEPoseControllerConfig(joint_names=self.arm_joint_names, pos_lower=-0.1, pos_upper=0.1,
                                                rot_lower=-0.1, rot_upper=0.1, ee_link=self.ee_link_name,
                                                urdf_path=self.urdf_path, **kw)
            # absolute joint position target + velocity feed-forward (RL task control.mode: tcp_velocity)
            joint_pos_vel = PDJointPosVelControllerConfig(self.arm_joint_names, lower=None, upper=None,
                                                          vel_lower=-math.pi, vel_upper=math.pi,
                                                          normalize_action=False, **kw)
            return dict(pd_joint_pos=dict(arm=joint_pos), pd_joint_delta_pos=dict(arm=joint_delta),
                        pd_ee_pose=dict(arm=ee_pose), pd_ee_delta_pose=dict(arm=ee_delta),
                        pd_joint_pos_vel=dict(arm=joint_pos_vel))

        def _after_init(self):
            self.ee = sapien_utils.get_obj_by_name(self.robot.get_links(), self.ee_link_name)
            self.tcp = sapien_utils.get_obj_by_name(self.robot.get_links(), self.tcp_link_name)

    for uid, tool in (("doosan_m0609", None), ("doosan_m0609_pointed_tip", "pointed_tip"),
                      ("doosan_m0609_bare_force_sensor", "bare_force_sensor")):
        if uid in REGISTERED_AGENTS:
            continue
        cls = type(f"DoosanM0609_{tool or 'flange'}", (_DoosanM0609,),
                   {"uid": uid, "urdf_path": str(build_urdf(tool)), "tool": tool})
        register_agent()(cls)
    _REGISTERED = True
    return uids


def ik_ee_trajectory(positions, rotvecs, tool="pointed_tip", seed=READY_QPOS, *, eps=1e-6, max_iterations=1000):
    """Joint angles reproducing recorded EE poses (frame ``ee`` in ``base_link``).

    Kinematic damped least squares (SAPIEN/pinocchio) on the same derived URDF as the
    agent, warm-started from the previous solution so the trajectory stays on one
    IK branch (the default seed is READY_QPOS, facing the recorded workspace).
    Returns ``(q [N, 6], pos_err_m [N], rot_err_rad [N], converged [N])``; errors are
    measured by forward kinematics of the returned q, not taken from the solver.
    """
    import sapien
    from scipy.spatial.transform import Rotation

    P = np.asarray(positions, np.float64).reshape(-1, 3)
    RV = np.asarray(rotvecs, np.float64).reshape(-1, 3)
    if len(P) != len(RV) or not (np.isfinite(P).all() and np.isfinite(RV).all()):
        raise ValueError("ik_ee_trajectory: positions/rotvecs must be finite and of equal length")
    scene = sapien.Scene()
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    art = loader.load(str(build_urdf(tool)))
    pm = art.create_pinocchio_model()
    ee = [link.name for link in art.get_links()].index("ee")
    mask = np.ones(len(ARM_JOINTS), dtype=np.int32)
    q = np.asarray(seed, np.float64).copy()
    lo, hi = (np.asarray(x, np.float64) for x in zip(*[(j.limit[0][0], j.limit[0][1]) for j in art.get_active_joints()]))
    out = np.zeros((len(P), len(ARM_JOINTS)))
    perr, rerr, ok = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P), bool)
    for k, (p, rv) in enumerate(zip(P, RV)):
        R = Rotation.from_rotvec(rv)
        x, y, z, w = R.as_quat()
        q, ok[k], _ = pm.compute_inverse_kinematics(ee, sapien.Pose(p, [w, x, y, z]), initial_qpos=q,
                                                    active_qmask=mask, eps=eps, max_iterations=max_iterations,
                                                    dt=0.1, damp=1e-6)
        q = np.asarray(q, np.float64)
        if k == 0:  # first solution: shortest representative of each +-2pi joint, then continuity
            q = np.where((hi - lo) > 2 * np.pi, wrap_to_pi(q), q)
        pm.compute_forward_kinematics(q)
        T = pm.get_link_pose(ee)
        perr[k] = np.linalg.norm(np.asarray(T.p) - p)
        rerr[k] = (Rotation.from_quat([*T.q[1:], T.q[0]]).inv() * R).magnitude()
        ok[k] &= bool(((q >= lo - 1e-9) & (q <= hi + 1e-9)).all())
        out[k] = q
    return out, perr, rerr, ok
