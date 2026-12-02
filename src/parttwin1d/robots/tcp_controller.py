"""Batched (GPU) Doosan kinematics + the TCP controllers of the RL task (delta position, velocity).

The RL action is a normalized Cartesian TCP translation ``a in [-1, 1]^3`` at the policy rate
(10 Hz) with a fixed, configured tool orientation. Per policy step:

    delta      = a * max_step_m, then ||delta|| <= max_step_m (Euclidean norm bound)
    p_target   = clip(p_tcp(q_measured) + delta, workspace)          (measured TCP, not the last target)
    q_target   = IK(p_target, R_fixed)  warm-started at q_measured   (damped least squares, all on GPU)

``q_target`` is an ABSOLUTE joint target that the caller holds for every low-level control step
of the policy step (``pd_joint_pos``): the delta is applied once, never re-applied per substep.
The TCP -> flange relation of the agent's URDF is exact (``T_ee_tcp`` = translation along the
flange z), so solving the chain to the ``tcp`` link is the same as commanding the flange target
``T_world_ee = T_world_tcp @ inv(T_ee_tcp)``.

The chain (joint origins, axes, limits) is read from the same generated URDF the ManiSkill agent
loads (``robots.doosan.build_urdf``); ``tests/rl/test_tcp_controller.py`` checks FK against
SAPIEN/pinocchio.

``TcpVelocityController`` (task ``control.mode: tcp_velocity``) instead reads the action as a TCP linear
velocity and produces joint position + velocity references at every control step (see its docstring).
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _rpy_matrix(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


@dataclass(frozen=True)
class ChainJoint:
    name: str
    type: str            # revolute | fixed
    T_origin: np.ndarray  # parent link -> joint frame (4x4)
    axis: np.ndarray     # unit axis in the joint frame
    lower: float
    upper: float
    velocity: float = math.inf  # URDF <limit velocity> (rad/s)


def read_chain(urdf: str | Path, base: str = "base_link", tip: str = "tcp") -> list[ChainJoint]:
    """Serial chain base -> tip of a URDF (joint order = kinematic order)."""
    root = ET.parse(str(urdf)).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], tip
    while link != base:
        if link not in by_child:
            raise ValueError(f"{urdf}: no joint leads to link {link!r} (chain {base} -> {tip})")
        j = by_child[link]
        o = j.find("origin")
        T = np.eye(4)
        if o is not None:
            T[:3, :3] = _rpy_matrix([float(v) for v in o.get("rpy", "0 0 0").split()])
            T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        ax = j.find("axis")
        axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0, 0])
        lim = j.find("limit")
        lo, hi = (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else (-np.inf, np.inf)
        vmax = float(lim.get("velocity")) if lim is not None and lim.get("velocity") else math.inf
        if j.get("type") not in ("revolute", "fixed"):
            raise ValueError(f"unsupported joint type {j.get('type')} in the robot chain")
        chain.append(ChainJoint(j.get("name"), j.get("type"), T, axis / np.linalg.norm(axis), lo, hi, vmax))
        link = j.find("parent").get("link")
    return chain[::-1]


def so3_log(R):
    """Rotation vectors [B,3] of rotation matrices [B,3,3] (torch, stable near 0 and pi)."""
    import torch

    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos = ((tr - 1) / 2).clamp(-1.0, 1.0)
    ang = torch.acos(cos)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    sin = torch.sin(ang)
    small = sin.abs() < 1e-6
    k = torch.where(small, 0.5 + ang * ang / 12.0, ang / (2 * sin.clamp_min(1e-12)))
    out = v * k[..., None]
    # near pi: axis from the diagonal (v ~ 0 there)
    near_pi = (ang > math.pi - 1e-3)
    if bool(near_pi.any()):
        d = torch.stack([R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]], -1)
        axis = torch.sqrt(((d + 1) / 2).clamp_min(0))
        sgn = torch.sign(v)
        sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
        out = torch.where(near_pi[..., None], axis * sgn * ang[..., None], out)
    return out


class BatchedKinematics:
    """FK / geometric Jacobian / DLS IK of a revolute serial chain, batched over environments."""

    def __init__(self, urdf: str | Path, *, base: str = "base_link", tip: str = "tcp", T_world_base=None,
                 device: str = "cuda", dtype=None):
        import torch

        self.device = torch.device(device)
        self.dtype = dtype or torch.float64
        self.chain = read_chain(urdf, base, tip)
        self.joint_names = [j.name for j in self.chain if j.type == "revolute"]
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=self.dtype, device=self.device)  # noqa: E731
        self._T = [t(j.T_origin) for j in self.chain]
        self._axis = [t(j.axis) for j in self.chain]
        self._rev = [j.type == "revolute" for j in self.chain]
        self.lower = t([j.lower for j in self.chain if j.type == "revolute"])
        self.upper = t([j.upper for j in self.chain if j.type == "revolute"])
        self.vel_limit = t([j.velocity for j in self.chain if j.type == "revolute"])
        self.T_world_base = t(np.eye(4) if T_world_base is None else T_world_base)
        self.dof = len(self.joint_names)

    @staticmethod
    def _axis_angle(axis, angle):
        """Rodrigues: [B,3,3] rotation about a fixed unit axis [3] by angles [B]."""
        import torch

        x, y, z = axis
        c, s = torch.cos(angle), torch.sin(angle)
        C = 1 - c
        R = torch.stack([c + x * x * C, x * y * C - z * s, x * z * C + y * s,
                         y * x * C + z * s, c + y * y * C, y * z * C - x * s,
                         z * x * C - y * s, z * y * C + x * s, c + z * z * C], -1)
        return R.reshape(*angle.shape, 3, 3)

    def forward(self, q):
        """q [B,dof] -> (T_world_tip [B,4,4], joint axes in world [B,dof,3], joint origins [B,dof,3])."""
        import torch

        q = q.to(self.dtype)
        B = q.shape[0]
        T = self.T_world_base.expand(B, 4, 4).clone()
        axes, origins, k = [], [], 0
        for Tj, ax, rev in zip(self._T, self._axis, self._rev):
            T = T @ Tj
            if rev:
                axes.append(T[:, :3, :3] @ ax)
                origins.append(T[:, :3, 3])
                R = self._axis_angle(ax, q[:, k])
                M = torch.eye(4, dtype=self.dtype, device=self.device).expand(B, 4, 4).clone()
                M[:, :3, :3] = R
                T = T @ M
                k += 1
        return T, torch.stack(axes, 1), torch.stack(origins, 1)

    def jacobian(self, q):
        """Geometric Jacobian of the tip [B,6,dof] (rows: linear, angular) and T_world_tip."""
        import torch

        T, z, o = self.forward(q)
        p = T[:, None, :3, 3]
        Jv = torch.cross(z, p - o, dim=-1)
        return torch.cat([Jv.transpose(1, 2), z.transpose(1, 2)], 1), T

    def ik(self, p_target, R_target, q0, *, iters: int = 30, damping: float = 1e-3, max_dq: float = 0.2,
           pos_tol: float = 5e-4, rot_tol: float = 5e-3):
        """Damped least squares to a full tip pose; returns (q, pos_err [B], rot_err [B], ok [B])."""
        import torch

        q = q0.to(self.dtype).clone()
        pt, Rt = p_target.to(self.dtype), R_target.to(self.dtype)
        eye = torch.eye(6, dtype=self.dtype, device=self.device)
        for _ in range(iters):
            J, T = self.jacobian(q)
            e = torch.cat([pt - T[:, :3, 3], so3_log(Rt @ T[:, :3, :3].transpose(1, 2))], -1)
            A = J @ J.transpose(1, 2) + (damping ** 2) * eye
            dq = (J.transpose(1, 2) @ torch.linalg.solve(A, e[..., None]))[..., 0]
            n = dq.abs().amax(-1, keepdim=True)
            dq = dq * torch.clamp(max_dq / n.clamp_min(1e-12), max=1.0)
            q = torch.minimum(torch.maximum(q + dq, self.lower), self.upper)
        T, _, _ = self.forward(q)
        pe = torch.linalg.norm(pt - T[:, :3, 3], dim=-1)
        re = torch.linalg.norm(so3_log(Rt @ T[:, :3, :3].transpose(1, 2)), dim=-1)
        return q, pe, re, (pe < pos_tol) & (re < rot_tol)


@dataclass(frozen=True)
class TcpControlConfig:
    max_step_m: float
    R_world_tcp: tuple            # fixed tool orientation (3x3, row-major nested)
    workspace_lo: tuple
    workspace_hi: tuple
    ik_iters: int = 30
    ik_damping: float = 1e-3
    ik_pos_tol_m: float = 5e-4
    ik_rot_tol_rad: float = 5e-3


class TcpDeltaController:
    """Normalized 3D TCP translation -> absolute joint targets (one target per policy step)."""

    def __init__(self, kin: BatchedKinematics, cfg: TcpControlConfig):
        import torch

        self.kin, self.cfg = kin, cfg
        d = dict(dtype=kin.dtype, device=kin.device)
        self.R = torch.as_tensor(np.asarray(cfg.R_world_tcp, np.float64), **d)
        self.lo = torch.as_tensor(cfg.workspace_lo, **d)
        self.hi = torch.as_tensor(cfg.workspace_hi, **d)

    def tcp_pose(self, q):
        T, _, _ = self.kin.forward(q)
        return T

    def target(self, q_now, action):
        """q_now [B,dof] measured, action [B,3] already clipped to [-1,1].

        Returns dict: q_target [B,dof] (= q_now where IK failed), p_target [B,3], ik_ok [B] bool,
        norm_clipped [B] bool (Euclidean bound active), ws_clipped [B] bool, pos_err [B], rot_err [B].
        """
        import torch

        a = action.to(self.kin.dtype)
        delta = a * self.cfg.max_step_m
        n = torch.linalg.norm(delta, dim=-1, keepdim=True)
        norm_clipped = (n[:, 0] > self.cfg.max_step_m * (1 + 1e-9))
        delta = delta * torch.clamp(self.cfg.max_step_m / n.clamp_min(1e-12), max=1.0)
        p_now = self.tcp_pose(q_now)[:, :3, 3]
        p_raw = p_now + delta
        p_t = torch.minimum(torch.maximum(p_raw, self.lo), self.hi)
        ws_clipped = (p_t != p_raw).any(-1)
        R = self.R.expand(q_now.shape[0], 3, 3)
        q, pe, re, ok = self.kin.ik(p_t, R, q_now, iters=self.cfg.ik_iters, damping=self.cfg.ik_damping,
                                    pos_tol=self.cfg.ik_pos_tol_m, rot_tol=self.cfg.ik_rot_tol_rad)
        q = torch.where(ok[:, None], q, q_now.to(q.dtype))
        return {"q_target": q, "p_target": p_t, "ik_ok": ok, "norm_clipped": norm_clipped,
                "ws_clipped": ws_clipped, "pos_err": pe, "rot_err": re}


@dataclass(frozen=True)
class TcpVelocityConfig:
    max_speed_m_s: float          # Euclidean bound of the commanded TCP linear velocity
    max_acc_m_s2: float           # Euclidean bound of its change rate (applied at every control step)
    R_world_tcp: tuple            # fixed tool orientation (3x3, row-major nested)
    workspace_lo: tuple
    workspace_hi: tuple
    control_dt: float
    orientation_gain: float = 10.0  # 1/s, drives the reference orientation back to R_world_tcp
    damping: float = 1e-3           # DLS damping of the resolved-rate step
    pos_tol_m: float = 5e-4         # reference consistency (logged as ik_ok)
    rot_tol_rad: float = 5e-3


class TcpVelocityController:
    """Normalized 3D TCP velocity -> per-control-step joint (position, velocity) references (``pd_joint_pos_vel``).

    Per policy step (``begin``): ``v_des = a * max_speed`` (Euclidean bound); the joint reference is re-anchored at
    the MEASURED joints (no wind-up when the tool is blocked by contact). Per control step (``step``):

        v_cmd  <- v_cmd + clip_norm(v_des - v_cmd, max_acc * dt)      (rate limit, continuous across policy steps)
        p_ref  <- clip(p_ref + v_cmd * dt, workspace)                  (component zeroed in v_cmd when clipped)
        qd_ref  = DLS(J(q_ref)) [ (p_ref - p(q_ref)) / dt ; k_R log(R_fixed R(q_ref)^T) ], scaled to the URDF
                  joint speed limits
        q_ref  <- clip(q_ref + qd_ref * dt, joint limits)

    and the drive gets ``[q_ref, qd_ref]`` (position target + velocity feed-forward). A zero action ramps the
    commanded velocity to zero within ``max_speed / max_acc`` seconds (rest-to-rest). The same rate limiter must run
    in the real-robot driver (TCP velocity commands, e.g. a speedl-type interface) for sim/real equivalence.
    """

    def __init__(self, kin: BatchedKinematics, cfg: TcpVelocityConfig, num_envs: int):
        import torch

        self.kin, self.cfg = kin, cfg
        d = dict(dtype=kin.dtype, device=kin.device)
        self.R = torch.as_tensor(np.asarray(cfg.R_world_tcp, np.float64), **d)
        self.lo = torch.as_tensor(cfg.workspace_lo, **d)
        self.hi = torch.as_tensor(cfg.workspace_hi, **d)
        self.B = num_envs
        self.v_cmd = torch.zeros(num_envs, 3, **d)
        self.v_des = torch.zeros(num_envs, 3, **d)
        self.q_ref = self.p_ref = None
        self.eye = torch.eye(6, **d)

    def reset(self, idx=None):
        """Commanded velocity to zero (episode start at rest) for envs ``idx`` (all if None)."""
        if idx is None:
            self.v_cmd.zero_()
            self.v_des.zero_()
        else:
            self.v_cmd[idx] = 0
            self.v_des[idx] = 0

    def begin(self, q_now, action):
        """New policy step: q_now [B,dof] measured, action [B,3] clipped to [-1, 1]. Returns norm_clipped [B]."""
        import torch

        v = action.to(self.kin.dtype) * self.cfg.max_speed_m_s
        n = torch.linalg.norm(v, dim=-1, keepdim=True)
        norm_clipped = n[:, 0] > self.cfg.max_speed_m_s * (1 + 1e-9)
        self.v_des = v * torch.clamp(self.cfg.max_speed_m_s / n.clamp_min(1e-12), max=1.0)
        self.q_ref = q_now.to(self.kin.dtype).clone()
        self.p_ref = self.kin.forward(self.q_ref)[0][:, :3, 3].clone()
        return norm_clipped

    def step(self):
        """One control step -> dict q_ref [B,dof], qd_ref [B,dof], v_cmd [B,3], ws_clipped [B], vel_scaled [B],
        ik_ok [B] (reference pose consistent within tolerance), pos_err [B], rot_err [B]."""
        import torch

        dt = self.cfg.control_dt
        dv = self.v_des - self.v_cmd
        n = torch.linalg.norm(dv, dim=-1, keepdim=True)
        self.v_cmd = self.v_cmd + dv * torch.clamp(self.cfg.max_acc_m_s2 * dt / n.clamp_min(1e-12), max=1.0)
        p_raw = self.p_ref + self.v_cmd * dt
        p_new = torch.minimum(torch.maximum(p_raw, self.lo), self.hi)
        clipped = p_new != p_raw
        self.v_cmd = torch.where(clipped, torch.zeros_like(self.v_cmd), self.v_cmd)
        self.p_ref = p_new
        J, T = self.kin.jacobian(self.q_ref)
        R = self.R.expand(self.B, 3, 3)
        w = self.cfg.orientation_gain * so3_log(R @ T[:, :3, :3].transpose(1, 2))
        xd = torch.cat([(self.p_ref - T[:, :3, 3]) / dt, w], -1)
        A = J @ J.transpose(1, 2) + (self.cfg.damping ** 2) * self.eye
        qd = (J.transpose(1, 2) @ torch.linalg.solve(A, xd[..., None]))[..., 0]
        ratio = (qd.abs() / self.kin.vel_limit).amax(-1, keepdim=True)
        qd = qd / ratio.clamp_min(1.0)
        q_new = torch.minimum(torch.maximum(self.q_ref + qd * dt, self.kin.lower), self.kin.upper)
        qd = (q_new - self.q_ref) / dt  # consistent with the joint-limit clamp
        self.q_ref = q_new
        T2 = self.kin.forward(q_new)[0]
        pe = torch.linalg.norm(self.p_ref - T2[:, :3, 3], dim=-1)
        re = torch.linalg.norm(so3_log(R @ T2[:, :3, :3].transpose(1, 2)), dim=-1)
        return {"q_ref": q_new, "qd_ref": qd, "v_cmd": self.v_cmd.clone(), "ws_clipped": clipped.any(-1),
                "vel_scaled": ratio[:, 0] > 1.0, "ik_ok": (pe < self.cfg.pos_tol_m) & (re < self.cfg.rot_tol_rad),
                "pos_err": pe, "rot_err": re}
