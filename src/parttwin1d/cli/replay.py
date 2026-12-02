"""``parttwin replay``: replay a recorded real demo in the twin and render it from the real cameras.

    parttwin replay --config configs/real/red_fridge_estimated_doosan.yaml \\
        --episode assets/replay/final_red_fridge_episode_000000 [--frames 118 130 | --all] [--cameras cam_001 cam_002]

The recorded robot motion (``<episode>/metadata/raw/episode_*.parquet``, 50 Hz EE poses) is replayed under
physics from the start of the recording (``sim.replay.replay_ee``: IK -> ``pd_joint_pos``, one control step
per sample; the object is free and moves only through contact with the robot and its joint dynamics). At the
RGB-D frames FIRST..LAST (inclusive; default / --all: every frame of the episode; frame -> sample from
``frame_timestamps.csv``) each selected camera renders
the Gaussians (object + background, gsplat) composited with the SAPIEN robot, and is saved with the real image.

Output (default ``outputs/replay/<episode>_f<FIRST>-<LAST>``, ``outputs/replay/<episode>_all`` for all frames):
    <cam>/frame_NNNNNN_sim.png     the twin
    <cam>/frame_NNNNNN_real.png    the recorded RGB (copy)
    <cam>/frame_NNNNNN_pair.png    real | sim side by side
    <cam>_pair.gif                 the pairs over the frames
    replay.json                    per frame: time, sample, simulated object q, robot tracking error, TCP
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="parttwin replay", description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="twin config with the real rig + doosan_m0609_<tool>")
    ap.add_argument("--episode", required=True, type=Path, help="converted real episode (rgb/, metadata/raw/*.parquet)")
    rng = ap.add_mutually_exclusive_group()
    rng.add_argument("--frames", nargs=2, type=int, default=None, metavar=("FIRST", "LAST"),
                     help="RGB-D frame range, both included")
    rng.add_argument("--all", action="store_true", help="every RGB-D frame of the episode (the default)")
    ap.add_argument("--cameras", nargs="+", default=None, help="camera names (default: all in the config)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--sim-backend", choices=("physx_cpu", "physx_cuda"), default=None)
    a = ap.parse_args(argv)

    from PIL import Image

    from ..config import load_config
    from ..rendering.cameras import RenderCamera
    from ..rendering.gsplat_backend import ArticulatedGaussianRenderer
    from ..rendering.observations import rgb_uint8, save_gif
    from ..rendering.robot_layer import composite_robot, robot_layer
    from ..sim.replay import load_recorded_ee, replay_ee

    cfg = load_config(a.config)
    specs = [c for c in cfg.cameras if a.cameras is None or c.name in a.cameras]
    missing = sorted(set(a.cameras or []) - {c.name for c in specs})
    if missing or not specs:
        raise SystemExit(f"cameras {missing or a.cameras} not in the config ({[c.name for c in cfg.cameras]})")
    if not (a.episode / "metadata" / "raw").is_dir():
        raise SystemExit(f"{a.episode}: not a converted episode (no metadata/raw/); copy it from "
                         f".../Sapien/output/real/{a.episode.name}")
    rec = load_recorded_ee(a.episode)
    every = a.frames is None
    first, last = (min(rec["frame_sample"]), max(rec["frame_sample"])) if every else a.frames
    if first > last:
        raise SystemExit("--frames FIRST LAST with FIRST <= LAST")
    frames = list(range(first, last + 1))
    absent = [f for f in frames if f not in rec["frame_sample"]]
    if absent:
        raise SystemExit(f"frames {absent} not in {a.episode}/metadata/frame_timestamps.csv")
    sample_frame = {rec["frame_sample"][f]: f for f in frames}
    out = a.out or Path("outputs/replay") / (f"{a.episode.name}_all" if every
                                              else f"{a.episode.name}_f{first:03d}-{last:03d}")
    for c in specs:
        (out / c.name).mkdir(parents=True, exist_ok=True)

    renderer = ArticulatedGaussianRenderer.from_config(cfg)
    cams = [RenderCamera.from_spec(c) for c in specs]
    pairs = {c.name: [] for c in specs}
    rows, bound = [], []

    def on_step(k, env, drv):
        f = sample_frame.get(k)
        if f is None:
            return
        if not bound:
            renderer.bind_articulation(env.unwrapped.twin)
            bound.append(True)
        snap = drv.snapshot("dynamics", note=f"replay frame {f}")
        renderer.update_from_snapshot(snap)
        for cam in cams:
            res = composite_robot(renderer.render(cam), robot_layer(env, cam.name))
            sim = rgb_uint8(res.rgb.detach().cpu().numpy())
            real_p = a.episode / "rgb" / cam.name / f"frame_{f:06d}.png"
            name = out / cam.name / f"frame_{f:06d}"
            Image.fromarray(sim).save(f"{name}_sim.png")
            real = np.asarray(Image.open(real_p).convert("RGB"))
            shutil.copy2(real_p, f"{name}_real.png")
            pair = np.concatenate([real, sim], axis=1)
            Image.fromarray(pair).save(f"{name}_pair.png")
            pairs[cam.name].append(pair)
        tcp = drv.robot.tcp_pose()
        rows.append({"frame": f, "sample": k, "t_s": float(rec["timestamp_s"][k]),
                     "object_q": dict(zip([j.name for j in drv.joints], drv.get_q().tolist())),
                     "robot_q": drv.robot.get_q().tolist(),
                     "tcp_position_m": None if tcp is None else np.asarray(tcp)[:3, 3].tolist(),
                     "recorded_ee_position_m": rec["ee_position_m"][k].tolist()})
        print(f"[replay] frame {f} (t {rec['timestamp_s'][k]:.2f} s): object q "
              + ", ".join(f"{n} {v:+.4f}" for n, v in rows[-1]["object_q"].items()), flush=True)

    res = replay_ee(cfg, rec["timestamp_s"], rec["ee_position_m"], rec["ee_rotvec_rad"], hold_s=0.0,
                    n_samples=max(sample_frame) + 1, sim_backend=a.sim_backend, render_backend="gpu", on_step=on_step)
    for name, fr in pairs.items():
        save_gif(fr, out / f"{name}_pair.gif", 200)
    for r in rows:
        r["robot_track_err_rad"] = float(res["robot_track_err_rad"][r["sample"]])
    report = {"config": str(Path(a.config).resolve()), "episode": str(a.episode.resolve()),
              "robot_source": str(rec["parquet"]), "frames": [first, last], "cameras": [c.name for c in specs],
              "physics": "replayed from sample 0 (recording start): IK of the recorded EE poses -> pd_joint_pos, "
                         "object free (joint dynamics + robot contact)",
              "ik_max_pos_err_m": res["ik_max_pos_err_m"], "ik_max_rot_err_rad": res["ik_max_rot_err_rad"],
              "robot_track_err_max_rad": float(res["robot_track_err_rad"].max()), "per_frame": rows}
    (out / "replay.json").write_text(json.dumps(report, indent=2))
    print(f"[replay] wrote {len(frames)} frames x {len(specs)} cameras to {out.resolve()}", flush=True)
    return 0
