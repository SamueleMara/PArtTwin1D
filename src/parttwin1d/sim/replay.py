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


def load_recorded_ee(episode_dir) -> dict:
    """Recorded robot state of a converted real episode (``<episode>/metadata``).

    ``raw/episode_000000.parquet`` (LeRobot, 50 Hz): ``observation.state`` = EE position [m] + rotation
    vector [rad] of frame ``ee`` in base_link (+ hand channels, unused). ``frame_timestamps.csv`` maps the
    RGB-D frame ``frame_index`` (image ``rgb/cam_NNN/frame_{f:06d}.png``) to the sample ``source_frame_index``.
    """
    import csv
    from pathlib import Path

    import pyarrow.parquet as pq

    md = Path(episode_dir) / "metadata"
    raw = sorted((md / "raw").glob("episode_*.parquet"))
    if len(raw) != 1:
        raise FileNotFoundError(f"{md / 'raw'}: expected one episode_*.parquet, found {[p.name for p in raw]}")
    tab = pq.read_table(raw[0], columns=["timestamp", "frame_index", "observation.state"])
    idx = np.asarray(tab.column("frame_index").to_pylist(), int)
    if not (idx == np.arange(len(idx))).all():
        raise ValueError(f"{raw[0]}: frame_index is not 0..N-1")
    state = np.asarray(tab.column("observation.state").to_pylist(), np.float64)
    rows = list(csv.DictReader(open(md / "frame_timestamps.csv")))
    frame_sample = {int(r["frame_index"]): int(r["source_frame_index"]) for r in rows}
    return {"parquet": raw[0], "timestamp_s": np.asarray(tab.column("timestamp").to_pylist(), np.float64),
            "ee_position_m": state[:, :3], "ee_rotvec_rad": state[:, 3:6], "frame_sample": frame_sample}


def replay_recorded_ee(cfg, measurements_npz, *, hold_s: float = 2.0, sim_backend: str | None = None) -> dict:
    m = np.load(measurements_npz)
    return replay_ee(cfg, m["timestamp_s"], m["ee_position_m"], m["ee_rotvec_rad"], hold_s=hold_s,
                     sim_backend=sim_backend)


def replay_ee(cfg, timestamp_s, ee_position_m, ee_rotvec_rad, *, hold_s: float = 2.0, n_samples: int | None = None,
              sim_backend: str | None = None, render_backend: str = "none", on_step=None) -> dict:
    """Physics replay of recorded EE poses; ``on_step(k, env, driver)`` runs after control step k (sample k)."""
    import torch

    from ..robots.doosan import ik_ee_trajectory
    from .articulation import ArticulationDriver
    from .env import create_env

    if cfg.robot is None or not cfg.robot.uid.startswith("doosan_m0609_"):
        raise ValueError("replay needs a doosan_m0609_<tool> robot config")
    t = np.asarray(timestamp_s, np.float64)
    rate = 1.0 / float(np.median(np.diff(t)))
    if abs(rate - cfg.sim.control_freq) > 0.5:
        raise ValueError(f"recording at {rate:.2f} Hz but sim.control_freq = {cfg.sim.control_freq}")
    n = len(t) if n_samples is None else int(n_samples)
    tool = cfg.robot.uid.removeprefix("doosan_m0609_")
    seed = cfg.robot.initial_qpos if not isinstance(cfg.robot.initial_qpos, str) else None
    q_ik, perr, rerr, ok = ik_ee_trajectory(np.asarray(ee_position_m)[:n], np.asarray(ee_rotvec_rad)[:n], tool,
                                            **({"seed": np.asarray(seed)} if seed is not None else {}))
    if not ok.all():
        raise RuntimeError(f"IK failed at samples {np.flatnonzero(~ok)[:10].tolist()}")
    env = create_env(cfg, sim_backend, render_backend=render_backend)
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
            if on_step is not None:
                on_step(k, env, d)
        joints = [j.name for j in d.joints]
    finally:
        env.close()
    return {"rate_hz": rate, "object_joints": joints, "object_q": obj_q, "robot_track_err_rad": track,
            "robot_q_ik": q_ik, "ik_max_pos_err_m": float(perr.max()), "ik_max_rot_err_rad": float(rerr.max()),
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
