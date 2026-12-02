"""``parttwin robot-branch``: pick the Doosan IK branch the real arm used, from the measured depth.

    parttwin robot-branch --config configs/real/robot_dog_estimated_doosan.yaml \\
        --episode assets/replay/final_robot_dog_episode_000000 [--frames 8] [--write]

The recordings hold only the EE pose (``observation.state`` = position + rotation vector, + hand channels;
no joint positions anywhere in the dataset), so the arm configuration (shoulder / elbow / wrist branch) is
not in the data. This enumerates every IK solution of the first recorded pose (multi-seed pinocchio IK,
deduplicated mod 2 pi), follows each branch over the whole recording (warm-started IK, rejected if it fails
or jumps), and renders the robot in each from the real cameras at evenly spaced RGB-D frames. Score: share of
the simulated robot pixels whose measured depth (``depth_npy``) is within 5 cm of the simulated depth, pooled
over cameras and frames (as ``parttwin real-check``). --write puts the best branch's first joint vector in the
config's ``robot.initial_qpos``, which ``parttwin replay`` uses as the IK seed.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

import numpy as np

MAX_STEP_RAD = 0.3   # warm-started IK jumping more than this between 50 Hz samples = left the branch


def first_pose_branches(position, rotvec, tool: str, tol: float = 0.05) -> list[np.ndarray]:
    """Distinct IK solutions (each joint wrapped to [-pi, pi) where its range allows) of one EE pose."""
    import sapien
    from scipy.spatial.transform import Rotation

    from ..robots.doosan import ARM_JOINTS, build_urdf, wrap_to_pi

    scene = sapien.Scene()
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    art = loader.load(str(build_urdf(tool)))
    pm = art.create_pinocchio_model()
    ee = [link.name for link in art.get_links()].index("ee")
    lo, hi = (np.asarray(x, np.float64) for x in zip(*[(j.limit[0][0], j.limit[0][1]) for j in art.get_active_joints()]))
    x, y, z, w = Rotation.from_rotvec(rotvec).as_quat()
    target = sapien.Pose(np.asarray(position, np.float64), [w, x, y, z])
    mask = np.ones(len(ARM_JOINTS), dtype=np.int32)
    out: list[np.ndarray] = []
    for j1, j2, j3, j4, j5 in itertools.product(np.linspace(-np.pi, np.pi, 12, endpoint=False), (-1.2, 0.0, 1.2),
                                                (-1.8, 1.8), (0.0, np.pi), (-1.2, 1.2)):
        q, ok, _ = pm.compute_inverse_kinematics(ee, target, initial_qpos=np.array([j1, j2, j3, j4, j5, 0.0]),
                                                 active_qmask=mask, eps=1e-6, max_iterations=1000, dt=0.1, damp=1e-6)
        q = np.where((hi - lo) > 2 * np.pi, wrap_to_pi(q), np.asarray(q, np.float64))
        if ok and ((q >= lo) & (q <= hi)).all() and not any(np.abs(wrap_to_pi(q - b)).max() < tol for b in out):
            out.append(q)
    return out


def label(q) -> str:
    return (f"J1 {np.degrees(q[0]):+4.0f}  elbow {'+' if q[2] >= 0 else '-'}  wrist {'+' if q[4] >= 0 else '-'}")


def main(argv=None) -> int:
    from PIL import Image

    from ..config import load_config
    from ..robots.doosan import ik_ee_trajectory
    from ..sim.env import create_env
    from ..sim.replay import load_recorded_ee
    from ..sim.robot import RobotDriver
    from .real_check import _metrics, _render, _robot_seg_ids

    ap = argparse.ArgumentParser(prog="parttwin robot-branch", description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--episode", required=True, type=Path, help="converted episode (metadata/raw/*.parquet, depth_npy/)")
    ap.add_argument("--frames", type=int, default=8, help="evenly spaced RGB-D frames to score (default 8)")
    ap.add_argument("--write", action="store_true", help="set robot.initial_qpos in the config to the best branch")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if cfg.robot is None or not cfg.robot.uid.startswith("doosan_m0609_"):
        raise SystemExit("needs a doosan_m0609_<tool> robot config")
    tool = cfg.robot.uid.removeprefix("doosan_m0609_")
    if not (a.episode / "depth_npy").is_dir():
        raise SystemExit(f"{a.episode}: no depth_npy/ (needs the converted episode)")
    rec = load_recorded_ee(a.episode)
    fr = sorted(rec["frame_sample"])
    frames = [fr[i] for i in np.linspace(0, len(fr) - 1, min(a.frames, len(fr))).round().astype(int)]
    n = max(rec["frame_sample"].values()) + 1
    P, RV = rec["ee_position_m"][:n], rec["ee_rotvec_rad"][:n]

    branches = []
    for q0 in first_pose_branches(P[0], RV[0], tool):
        q, perr, rerr, ok = ik_ee_trajectory(P, RV, tool, seed=q0)
        step = float(np.abs(np.diff(q, axis=0)).max())
        if ok.all() and step < MAX_STEP_RAD:
            branches.append({"q": q, "q0": q[0], "max_step_rad": step})
        print(f"[branch] {label(q0)}: {'kept' if ok.all() and step < MAX_STEP_RAD else 'rejected'} "
              f"(IK ok {ok.mean() * 100:.0f}%, max step {step:.3f} rad)", flush=True)
    if not branches:
        raise SystemExit("no IK branch follows the whole recording")

    env = create_env(cfg, obs_mode="rgb+depth+segmentation", render_backend="gpu")
    try:
        env.reset(seed=0)
        drv = RobotDriver(env)
        seg = list(_robot_seg_ids(env))
        for b in branches:
            hit = tot = 0
            absd = []
            for f in frames:
                drv.set_q_kinematic(b["q"][rec["frame_sample"][f]])
                for cam, v in _render(env).items():
                    dp = a.episode / "depth_npy" / cam / f"frame_{f:06d}.npy"
                    if not dp.is_file():
                        continue
                    real = np.load(dp).astype(np.float64)
                    m = _metrics(v["depth"], np.isin(v["seg"], seg), real, np.zeros_like(real, bool))
                    if m["compared_px"]:
                        hit += m["within_5cm"] * m["compared_px"]
                        tot += m["compared_px"]
                        absd.append((m["abs_p50_m"], m["compared_px"]))
            b["within_5cm"] = hit / tot if tot else 0.0
            b["compared_px"] = int(tot)
            b["abs_p50_m"] = float(np.average([x for x, _ in absd], weights=[w for _, w in absd])) if absd else float("nan")
    finally:
        env.close()

    branches.sort(key=lambda b: -b["within_5cm"])
    cur = np.asarray(cfg.robot.initial_qpos, np.float64) if not isinstance(cfg.robot.initial_qpos, str) else None
    print(f"\n{'branch':<34} {'within 5cm':>10} {'|d| p50':>8} {'pixels':>8}  q0 [rad]")
    for b in branches:
        here = cur is not None and np.abs(b["q0"] - cur).max() < 0.05
        print(f"{label(b['q0']):<34} {b['within_5cm'] * 100:9.1f}% {b['abs_p50_m'] * 100:6.1f}cm {b['compared_px']:>8}  "
              f"{np.round(b['q0'], 3).tolist()}{'  <- config' if here else ''}")
    best = branches[0]
    print(f"\nbest: {label(best['q0'])} ({best['within_5cm'] * 100:.1f}% of {best['compared_px']} robot px within 5 cm, "
          f"frames {frames})")
    if a.write:
        text = a.config.read_text()
        qs = ", ".join(f"{v:.9f}" for v in best["q0"])
        new, k = re.subn(r"^(\s*)initial_qpos:.*$",
                         lambda m: f"{m.group(1)}initial_qpos: [{qs}]   # parttwin robot-branch: "
                                   f"{best['within_5cm'] * 100:.0f}% robot px within 5 cm of the measured depth",
                         text, count=1, flags=re.M)
        if k != 1:
            raise SystemExit(f"{a.config}: no robot.initial_qpos line")
        a.config.write_text(new)
        print(f"wrote robot.initial_qpos to {a.config}")
    (Path("outputs") / "robot_branch").mkdir(parents=True, exist_ok=True)
    (Path("outputs") / "robot_branch" / f"{a.episode.name}.json").write_text(json.dumps(
        {"config": str(a.config), "episode": str(a.episode), "frames": frames,
         "branches": [{k: (v.tolist() if isinstance(v, np.ndarray) and k == "q0" else v)
                       for k, v in b.items() if k != "q"} for b in branches]}, indent=2))
    return 0
