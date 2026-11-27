"""``parttwin refit-background``: re-calibrate a background capture's cameras onto the rig and re-fit its splats.

    parttwin refit-background --asset assets/real_objects/static_bg_dual_cam0_cam2_20261123_153949 \\
        --capture "<.../output/dual_cam0_cam2_20261123_153949>" --camera-map cam_000:cam_001,cam_002:cam_002 \\
        --reference-episode "<.../real/black_box_20261021_161154_episode_000003>" \\
        --out assets/real_objects/static_bg_dual_cam0_cam2_20261123_153949_rigcal

Each capture camera takes the pose of the same physical rig camera (the reference episode's
calibration); the trained Gaussians (latest ``point_cloud/iteration_*``) are fine-tuned on the
capture's own RGB (+ metric depth) under those poses. Writes the new PLY, a Graphdeco
``cameras.json`` with the rig-calibrated poses, and ``refit_report.json``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def _latest_ply(asset: Path) -> Path:
    its = sorted((asset / "point_cloud").glob("iteration_*/point_cloud.ply"),
                 key=lambda p: int(p.parent.name.split("_")[-1]) if p.parent.name.split("_")[-1].isdigit() else -1)
    if not its:
        raise FileNotFoundError(f"{asset}: no point_cloud/iteration_*/point_cloud.ply")
    return its[-1]


def main(argv=None) -> int:
    from PIL import Image

    from ..assets.background_refit import refit

    ap = argparse.ArgumentParser(prog="parttwin refit-background", description=__doc__.splitlines()[0])
    ap.add_argument("--asset", required=True, type=Path, help="trained background 3DGS dir (cameras.json, point_cloud/)")
    ap.add_argument("--capture", required=True, type=Path, help="capture dataset dir (rgb/, depth_npy/, metadata/)")
    ap.add_argument("--camera-map", required=True, help="capture:rig pairs, e.g. cam_000:cam_001,cam_002:cam_002")
    ap.add_argument("--reference-episode", required=True, type=Path, help="episode whose rig calibration is adopted")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--depth-weight", type=float, default=0.05)
    a = ap.parse_args(argv)
    cmap = dict(pair.split(":") for pair in a.camera_map.split(","))
    ply = _latest_ply(a.asset)
    old = {c["img_name"].split("/")[0]: c for c in json.loads((a.asset / "cameras.json").read_text())}
    rig = {c["name"]: c for c in json.loads((a.reference_episode / "metadata" / "cameras.json").read_text())["cameras"]}
    views, changes = [], {}
    for cap, rn in cmap.items():
        c = rig[rn]
        T_new = np.array(c["pose_matrix_4x4"], np.float64)
        T_old = np.eye(4)
        T_old[:3, :3], T_old[:3, 3] = np.array(old[cap]["rotation"]), np.array(old[cap]["position"])
        D = np.linalg.inv(T_old) @ T_new
        changes[cap] = {"rig_camera": rn, "translation_m": float(np.linalg.norm(D[:3, 3])),
                        "rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))))}
        print(f"{cap} -> rig {rn}: pose change {changes[cap]['translation_m'] * 1e3:.1f} mm, "
              f"{changes[cap]['rotation_deg']:.2f} deg", flush=True)
        dp = a.capture / "depth_npy" / cap / "frame_000000.npy"
        views.append({"name": cap, "K": [[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], "T_world_cam": T_new,
                      "rgb": np.asarray(Image.open(a.capture / "rgb" / cap / "frame_000000.png").convert("RGB")),
                      "depth": np.load(dp).astype(np.float32) if dp.is_file() else None})
    t0 = time.time()
    rep = refit(ply, views, a.out, iters=a.iters, depth_weight=a.depth_weight)
    rep.update({"source_asset": str(a.asset.resolve()), "source_ply": str(ply.resolve()),
                "source_ply_sha256": hashlib.sha256(ply.read_bytes()).hexdigest(), "capture": str(a.capture),
                "reference_rig_episode": str(a.reference_episode), "camera_map": cmap, "camera_pose_changes": changes,
                "seconds": time.time() - t0})
    (a.out / "refit_report.json").write_text(json.dumps(rep, indent=2))
    print(f"wrote {a.out} ({rep['seconds']:.0f} s)")
    return 0
