"""ManiSkill robot agent (e.g. Franka Panda) sharing the PhysX scene with the twin.

Two command modes, mirroring the twin's:

* kinematic  teleport the robot to q (``set_qpos``, zero qvel) and sync the
             controller + PhysX drive targets so it holds there afterwards.
* dynamics   every control step goes through ManiSkill's own controller:
             ``env.step(action)`` with ``action = joint targets`` for the
             ``pd_joint_pos`` controller (arm: one target per joint; gripper: the
             controlling finger joint, the mimic finger follows). The robot is
             then a real PD-actuated articulation that can push the twin.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RobotJoint:
    index: int        # index in the robot's active-joint order (= qpos order)
    name: str
    lower: float
    upper: float
    unit: str         # rad | m
    commanded: bool   # True if it is an action dimension (mimic joints follow)


class RobotDriver:
    def __init__(self, env):
        agent = env.agent
        if agent is None:
            raise ValueError("environment has no robot agent")
        self.env = env
        self.agent = agent
        self.robot = agent.robot
        self.uid = agent.uid
        self._active = list(self.robot.get_active_joints())
        names = [j.name for j in self._active]
        lim = self.robot.get_qlimits()[0].detach().cpu().numpy()
        # Action layout of ManiSkill's (combined) pd_joint_pos controller, per action
        # dimension: (joint, normalized?, physical low, physical high). Normalized
        # controllers (e.g. Panda gripper) take [-1, 1] mapped onto their physical
        # range; others take joint units (verified on panda: gripper 0.04 m sent
        # raw was executed as 0.016 m).
        self.action_joints: list[str] = []
        self._action_layout: list[tuple[str, bool, float, float]] = []
        self._mimic: dict[str, str] = {}
        ctrl = agent.controller
        subs = ctrl.controllers.values() if hasattr(ctrl, "controllers") else [ctrl]
        for c in subs:
            cfg = c.config
            if getattr(cfg, "use_delta", False) or not getattr(c, "sets_target_qpos", False):
                raise ValueError(f"{self.uid}: controller {type(c).__name__} is not an absolute joint-position "
                                 "controller; use control_mode 'pd_joint_pos'")
            mimic = dict(getattr(cfg, "mimic", None) or {})
            normalized = bool(getattr(c, "_normalize_action", False))
            if normalized:
                lo, hi = (c.action_space_low, c.action_space_high)
            else:
                lo, hi = (c.single_action_space.low, c.single_action_space.high)
            lo = np.asarray(lo.cpu() if hasattr(lo, "cpu") else lo, np.float64).reshape(-1)
            hi = np.asarray(hi.cpu() if hasattr(hi, "cpu") else hi, np.float64).reshape(-1)
            commanded = [jn for jn in cfg.joint_names if jn not in mimic]
            if len(commanded) != len(lo):
                raise ValueError(f"{self.uid}: {type(c).__name__} action dim {len(lo)} != joints {commanded}")
            for k, jn in enumerate(commanded):
                self.action_joints.append(jn)
                self._action_layout.append((jn, normalized, float(lo[k]), float(hi[k])))
            for jn, spec in mimic.items():
                self._mimic[jn] = spec["joint"]
        types = {j.name: j.type for j in self._active}
        self.joints = [RobotJoint(i, n, float(lim[i, 0]), float(lim[i, 1]),
                                  "m" if types[n] == "prismatic" else "rad", n in self.action_joints)
                       for i, n in enumerate(names)]
        self.joint_index = {j.name: j.index for j in self.joints}
        self.link_names = [link.name for link in self.robot.get_links()]
        self.target = self.get_q()  # desired q in active-joint order
        self.q0 = self.target.copy()  # configured initial configuration (after env reset)

    # ------------------------------------------------------------------ state
    @property
    def dof(self) -> int:
        return len(self.joints)

    def get_q(self) -> np.ndarray:
        return self.robot.get_qpos()[0].detach().cpu().numpy().astype(np.float64)

    def clamp(self, q) -> np.ndarray:
        q = np.asarray(q, np.float64).reshape(self.dof).copy()
        if not np.isfinite(q).all():
            raise ValueError(f"non-finite robot joint values {q}")
        for j in self.joints:
            q[j.index] = np.clip(q[j.index], j.lower, j.upper)
        for mimic, ctrl in self._mimic.items():  # keep mimic joints consistent
            q[self.joint_index[mimic]] = q[self.joint_index[ctrl]]
        return q

    def action(self) -> np.ndarray:
        """Controller action that makes ManiSkill's pd_joint_pos track ``self.target``."""
        out = []
        for jn, normalized, lo, hi in self._action_layout:
            v = float(np.clip(self.target[self.joint_index[jn]], lo, hi))
            out.append(2.0 * (v - lo) / (hi - lo) - 1.0 if normalized and hi > lo else v)
        return np.asarray(out, np.float64)

    # ------------------------------------------------------------------ commands
    def set_target(self, q) -> None:
        self.target = self.clamp(q)

    def set_joint_target(self, name: str, value: float) -> None:
        if name not in self.joint_index:
            raise KeyError(f"unknown robot joint {name!r}; joints: {list(self.joint_index)}")
        q = self.target.copy()
        q[self.joint_index[name]] = value
        self.set_target(q)

    def set_q_kinematic(self, q) -> None:
        """Teleport (no time passes) and hold: controller + PhysX targets synced."""
        import torch

        q = self.clamp(q)
        qt = torch.as_tensor(q[None], dtype=torch.float32, device=self.env.device)
        self.robot.set_qpos(qt)
        self.robot.set_qvel(torch.zeros_like(qt))
        self.robot.set_joint_drive_targets(qt, joints=self._active)
        env = self.env
        if env.gpu_sim_enabled:
            sc = env.scene
            sc.px.gpu_apply_articulation_target_position()
            sc._gpu_apply_all()
            sc.px.gpu_update_articulation_kinematics()
            sc._gpu_fetch_all()
        self.agent.controller.reset()  # controller targets := current qpos
        self.target = q

    def keyframe_or_q0(self) -> np.ndarray:
        return self.q0.copy()

    def keyframe(self, name: str = "rest") -> np.ndarray:
        from .env import robot_initial_qpos

        return robot_initial_qpos(self.agent, name)

    def tcp_pose(self) -> np.ndarray | None:
        from ..geometry.se3 import world_from_maniskill_pose

        tcp = getattr(self.agent, "tcp", None)
        return None if tcp is None else world_from_maniskill_pose(tcp.pose)
