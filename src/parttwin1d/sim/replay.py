"""Replay a recorded real robot motion in the twin under physics.

The recorded EE poses (50 Hz, frame ``ee`` in base_link) are turned into joint targets by
kinematic IK (``robots.doosan.ik_ee_trajectory``) and tracked by ManiSkill's
``pd_joint_pos`` controller, one control step per sample (control_freq must equal the
recording rate). The articulated object is free (passive hinge dynamics: URDF friction /
damping, contact with the robot), so its motion is a *prediction* of the twin, to be
compared with the reconstruction's joint trajectory.
"""
from __future__ import annotations

import numpy as np


def replay_recorded_ee(cfg, measurements_npz, *, hold_s: float = 2.0, sim_backend: str | None = None) -> dict:
    import torch

    from ..robots.doosan import ik_ee_trajectory
    from .articulation import ArticulationDriver
    from .env import create_env

    if cfg.robot is None or not cfg.robot.uid.startswith("doosan_m0609_"):
        raise ValueError("replay needs a doosan_m0609_<tool> robot config")
    m = np.load(measurements_npz)
    t = m["timestamp_s"]
    rate = 1.0 / float(np.median(np.diff(t)))
    if abs(rate - cfg.sim.control_freq) > 0.5:
        raise ValueError(f"recording at {rate:.2f} Hz but sim.control_freq = {cfg.sim.control_freq}")
    tool = cfg.robot.uid.removeprefix("doosan_m0609_")
    seed = cfg.robot.initial_qpos if not isinstance(cfg.robot.initial_qpos, str) else None
    q_ik, perr, rerr, ok = ik_ee_trajectory(m["ee_position_m"], m["ee_rotvec_rad"], tool,
                                            **({"seed": np.asarray(seed)} if seed is not None else {}))
    if not ok.all():
        raise RuntimeError(f"IK failed at samples {np.flatnonzero(~ok)[:10].tolist()}")
    env = create_env(cfg, sim_backend)
    try:
        env.reset(seed=0)
        d = ArticulationDriver(env, cfg)
        r = d.robot
        r.set_q_kinematic(q_ik[0])
        d.set_drive_mode("free")
        n_hold = int(round(hold_s * cfg.sim.control_freq))
        obj_q = np.zeros((len(q_ik) + n_hold, d.dof))
        track = np.zeros(len(q_ik))
        for k in range(len(q_ik) + n_hold):
            if k < len(q_ik):
                r.set_target(q_ik[k])
            env.step(torch.as_tensor(r.action()[None], dtype=torch.float32))
            obj_q[k] = d.get_q()
            if k < len(q_ik):
                track[k] = np.abs(r.get_q() - q_ik[k]).max()
        joints = [j.name for j in d.joints]
    finally:
        env.close()
    return {"rate_hz": rate, "object_joints": joints, "object_q": obj_q, "robot_track_err_rad": track,
            "ik_max_pos_err_m": float(perr.max()), "ik_max_rot_err_rad": float(rerr.max()),
            "n_recorded": len(q_ik), "n_hold": n_hold}


def compare_to_trajectory(result, trajectory_csv, *, samples_per_frame: int = 2) -> dict:
    """Object joint vs a reconstruction trajectory (``original_frame,q`` CSV, RGB-D frame index)."""
    import csv

    rows = list(csv.DictReader(open(trajectory_csv)))
    f = np.array([int(r["original_frame"]) for r in rows])
    q_rec = np.array([float(r["q"]) for r in rows])
    q_sim = result["object_q"][f * samples_per_frame, 0]
    err = np.abs(q_sim - q_rec)
    return {"frames": [int(f.min()), int(f.max())], "mean_abs_err_rad": float(err.mean()),
            "max_abs_err_rad": float(err.max()), "rec_end": float(q_rec[-1]), "sim_end": float(q_sim[-1]),
            "sim_after_hold": float(result["object_q"][-1, 0])}
