"""``parttwin real-check``: the simulated real rig against the recorded RGB-D frames.

For selected RGB-D frames of a real episode:

1. joint angles = IK of the recorded EE pose (``ik_ee_trajectory``, FK-checked);
2. the Doosan is teleported there in the PArtTwin ManiSkill env (PhysX, no time);
3. ManiSkill renders the robot from the config's sensor cameras (the real cameras:
   exact K and pose) -> RGB, depth (camera Z), per-link segmentation;
4. metrics on the robot pixels against the *measured* depth of the same frame:
   residual ``d_real - d_sim`` (median, |.| percentiles, share within 2/5 cm),
   excluding pixels without valid depth and pixels in the object mask;
5. a control: the same metrics with the robot base shifted by +3 cm in y — the
   metric must get worse, otherwise it cannot discriminate registration error;
6. the IK branch: the recorded poses are flange poses, so the wrist branch is not
   in the data. The other wrist branch (``wrist_flip``) is scored the same way;
   ``branch_check`` says which one the measured depth supports.

Outputs per frame/camera an overlay PNG (real RGB, sim robot tinted + residual map)
and ``real_check.json``. Nothing here calibrates or corrects the data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SHIFT_M = 0.03


def _robot_seg_ids(env) -> set:
    ids = set()
    for sid, obj in env.unwrapped.segmentation_id_map.items():
        name = getattr(obj, "name", "")
        if any(name.endswith(link.name) or name == link.name for link in env.agent.robot.get_links()):
            ids.add(int(sid))
    return ids


def _render(env):
    obs = env.unwrapped.get_obs()
    out = {}
    for cam, d in obs["sensor_data"].items():
        out[cam] = {"rgb": d["rgb"][0].cpu().numpy(), "depth": d["depth"][0, ..., 0].cpu().numpy().astype(np.float64) / 1000.0,
                    "seg": d["segmentation"][0, ..., 0].cpu().numpy()}
    return out


def _metrics(sim_depth, robot_mask, real_depth, obj_mask) -> dict:
    valid = robot_mask & np.isfinite(real_depth) & (real_depth > 0.05) & ~obj_mask
    n_robot = int(robot_mask.sum())
    r = real_depth[valid] - sim_depth[valid]
    if r.size == 0:
        return {"robot_px": n_robot, "compared_px": 0}
    a = np.abs(r)
    return {"robot_px": n_robot, "compared_px": int(r.size),
            "median_residual_m": float(np.median(r)), "abs_p50_m": float(np.percentile(a, 50)),
            "abs_p90_m": float(np.percentile(a, 90)),
            "within_2cm": float((a < 0.02).mean()), "within_5cm": float((a < 0.05).mean())}


def _pooled(report, key):
    vals = [(d[key]["compared_px"], d[key]["abs_p50_m"], d[key]["within_2cm"], d[key]["within_5cm"])
            for e in report["frames"] for d in e["cameras"].values() if d.get(key, {}).get("compared_px")]
    if not vals:
        return None
    w = np.array([v[0] for v in vals], np.float64)
    a = np.array([v[1:] for v in vals])
    return {"compared_px": int(w.sum()), "abs_p50_m_weighted": float(w @ a[:, 0] / w.sum()),
            "within_2cm": float(w @ a[:, 1] / w.sum()), "within_5cm": float(w @ a[:, 2] / w.sum())}


def _summary(report) -> dict:
    s = {k: _pooled(report, k) for k in ("registered", "control_shifted", "other_wrist_branch")}
    r, o = s["registered"], s["other_wrist_branch"]
    if r and o:
        s["branch_check"] = ("configured branch supported" if r["within_5cm"] >= o["within_5cm"]
                             else "OTHER wrist branch fits the measured depth better")
    return s


def _overlay(real_rgb, robot_mask, sim_depth, real_depth, path, title):
    from PIL import Image, ImageDraw

    rgb = real_rgb.astype(np.float64)
    tint = rgb.copy()
    tint[robot_mask] = 0.45 * rgb[robot_mask] + 0.55 * np.array([40, 230, 90])
    edge = robot_mask & ~(np.roll(robot_mask, 1, 0) & np.roll(robot_mask, -1, 0) & np.roll(robot_mask, 1, 1)
                          & np.roll(robot_mask, -1, 1))
    tint[edge] = [255, 255, 0]
    res = np.full(real_rgb.shape, 30.0)
    ok = robot_mask & np.isfinite(real_depth) & (real_depth > 0.05)
    r = np.clip((real_depth - sim_depth) / 0.05, -1, 1)  # +-5 cm full scale; blue: real closer
    res[ok] = np.stack([255 * np.clip(r[ok], 0, 1), 255 * (1 - np.abs(r[ok])), 255 * np.clip(-r[ok], 0, 1)], -1)
    img = Image.fromarray(np.concatenate([tint, res], 1).astype(np.uint8))
    ImageDraw.Draw(img).text((8, 8), title, fill=(255, 255, 255))
    img.save(path)


def run(config, episode, frames, out_dir, measurements=None, overlays=True) -> dict:
    from PIL import Image

    from ..assets.real_rig import frame_paths, load_episode
    from ..config import load_config
    from ..robots.doosan import READY_QPOS, ik_ee_trajectory, wrist_flip
    from ..sim.env import create_env

    cfg = load_config(config)
    if cfg.robot is None or not cfg.robot.uid.startswith("doosan_m0609_"):
        raise ValueError(f"{config}: needs a doosan_m0609_<tool> robot (use `parttwin import-real`)")
    tool = cfg.robot.uid.removeprefix("doosan_m0609_")
    if not np.allclose(cfg.robot.T_world_base, np.eye(4)):
        raise ValueError("real-check assumes world = robot base_link (T_world_base = identity)")
    epi = load_episode(episode, measurements)
    if (epi["tool"] or {}).get("tool") != tool:
        raise ValueError(f"episode tool {(epi['tool'] or {}).get('tool')!r} != config tool {tool!r}")
    seed = cfg.robot.initial_qpos if not isinstance(cfg.robot.initial_qpos, str) else READY_QPOS
    q, perr, rerr, ok = ik_ee_trajectory(epi["ee_position_m"], epi["ee_rotvec_rad"], tool, seed=seed)
    if not ok.all():
        raise RuntimeError(f"IK failed on frames {np.flatnonzero(~ok)[:10].tolist()}")
    q_alt, _, _, ok_alt = ik_ee_trajectory(epi["ee_position_m"], epi["ee_rotvec_rad"], tool, seed=wrist_flip(q[0]))
    frames = [int(f) for f in frames] if frames else [0, len(q) // 2, len(q) - 1]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = create_env(cfg, obs_mode="rgb+depth+segmentation", render_backend="gpu")
    report = {"config": str(cfg.source), "episode": str(epi["episode_dir"]), "measurements_sha256": epi["sha256"],
              "ik": {"frames": len(q), "max_pos_err_m": float(perr.max()), "max_rot_err_deg": float(np.degrees(rerr.max())),
                     "max_dq_between_frames_rad": float(np.abs(np.diff(q, axis=0)).max()) if len(q) > 1 else 0.0},
              "control_shift_m": [0.0, SHIFT_M, 0.0], "frames": []}
    try:
        env.reset(seed=0)
        from ..sim.robot import RobotDriver

        drv = RobotDriver(env)
        seg_ids = _robot_seg_ids(env)
        if not seg_ids:
            raise RuntimeError("no robot segmentation ids found")
        robot = env.agent.robot
        base_pose = robot.pose
        for f in frames:
            drv.set_q_kinematic(q[f])
            tcp = drv.tcp_pose()
            entry = {"frame": f, "timestamp_s": float(epi["timestamp_s"][f]), "q": q[f].tolist(),
                     "tcp_world": tcp[:3, 3].tolist(), "cameras": {}}
            views = _render(env)
            import sapien

            robot.set_pose(sapien.Pose(p=(base_pose.p[0].cpu().numpy() + [0, SHIFT_M, 0]).tolist(),
                                       q=base_pose.q[0].cpu().numpy().tolist()))
            shifted = _render(env)
            robot.set_pose(base_pose)
            alt = None
            if ok_alt[f]:
                drv.set_q_kinematic(q_alt[f])
                alt = _render(env)
            for cam, v in views.items():
                p = frame_paths(epi["episode_dir"], cam, f)
                real_rgb = np.asarray(Image.open(p["rgb"]).convert("RGB"))
                real_depth = np.load(p["depth"]).astype(np.float64)
                obj = np.asarray(Image.open(p["mask"]).convert("L")) > 127 if p["mask"].is_file() else np.zeros_like(real_depth, bool)
                if real_rgb.shape[:2] != v["depth"].shape:
                    raise ValueError(f"{cam}: real image {real_rgb.shape[:2]} != sim {v['depth'].shape}")
                m = np.isin(v["seg"], list(seg_ids))
                ms = np.isin(shifted[cam]["seg"], list(seg_ids))
                entry["cameras"][cam] = {"registered": _metrics(v["depth"], m, real_depth, obj),
                                         "control_shifted": _metrics(shifted[cam]["depth"], ms, real_depth, obj)}
                if alt is not None:
                    entry["cameras"][cam]["other_wrist_branch"] = _metrics(
                        alt[cam]["depth"], np.isin(alt[cam]["seg"], list(seg_ids)), real_depth, obj)
                if overlays:
                    _overlay(real_rgb, m, v["depth"], real_depth, out / f"overlay_{cam}_frame_{f:06d}.png",
                             f"{cam} frame {f}  sim robot (green) over real RGB | depth residual real-sim (+-5cm)")
            report["frames"].append(entry)
    finally:
        env.close()
    report["summary"] = _summary(report)
    (out / "real_check.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="parttwin real-check", description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="config written by `parttwin import-real`")
    ap.add_argument("--episode", required=True, help="real dataset episode dir")
    ap.add_argument("--measurements", default=None)
    ap.add_argument("--frames", type=int, nargs="*", default=None, help="RGB-D frame ids (default: first, middle, last)")
    ap.add_argument("--out", default="outputs/real_check")
    a = ap.parse_args(argv)
    rep = run(a.config, a.episode, a.frames, a.out, a.measurements)
    ik = rep["ik"]
    print(f"IK over {ik['frames']} frames: max {ik['max_pos_err_m']*1e3:.4f} mm, {ik['max_rot_err_deg']:.5f} deg")
    print(f"{'frame':>6} {'cam':>8} {'robot px':>9} {'cmp px':>7} {'median r':>9} {'|r| p50':>8} {'<2cm':>6} {'<5cm':>6} | shifted +3cm y: {'|r| p50':>8} {'<2cm':>6}")
    for e in rep["frames"]:
        for cam, d in e["cameras"].items():
            r, s = d["registered"], d["control_shifted"]
            if not r.get("compared_px"):
                print(f"{e['frame']:>6} {cam:>8} {r['robot_px']:>9} {'-':>7}  (robot not visible / no valid depth)")
                continue
            print(f"{e['frame']:>6} {cam:>8} {r['robot_px']:>9} {r['compared_px']:>7} {r['median_residual_m']*100:>8.2f}c "
                  f"{r['abs_p50_m']*100:>7.2f}c {r['within_2cm']:>6.2f} {r['within_5cm']:>6.2f} | "
                  f"{s.get('abs_p50_m', float('nan'))*100:>15.2f}c {s.get('within_2cm', float('nan')):>6.2f}")
    for k, v in rep["summary"].items():
        if isinstance(v, dict):
            print(f"pooled {k:20s}: px {v['compared_px']:7d}  |r| p50 {v['abs_p50_m_weighted']*100:5.2f} cm  "
                  f"<2cm {v['within_2cm']:.2f}  <5cm {v['within_5cm']:.2f}")
        elif v:
            print(f"{k}: {v}")
    print(f"wrote {Path(a.out) / 'real_check.json'} and overlays")
    return 0
