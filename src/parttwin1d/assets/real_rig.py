"""Import the real acquisition rig (cameras + robot frame) from a dataset episode.

Source: ``<episode>/metadata/cameras.json`` written by the real-data conversion:
rectified, undistorted PINHOLE intrinsics and OpenCV optical camera-to-world poses
in the robot ``base_link`` frame. Hence in simulation world = robot base_link and
``robot.T_world_base`` = identity. Calibration status strings are carried over
verbatim (e.g. ``OPERATOR_APPLIED_ROBOT_REGISTRATION_UNVERIFIED``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..geometry.cameras import validate_K
from ..geometry.se3 import validate_se3


def load_rig(cameras_json: str | Path) -> dict:
    path = Path(cameras_json)
    raw = path.read_bytes()
    d = json.loads(raw)
    if d.get("coordinate_frame") != "base_link":
        raise ValueError(f"{path}: expected coordinate_frame 'base_link', got {d.get('coordinate_frame')!r}")
    cams = []
    for c in d["cameras"]:
        if c.get("pose_convention") != "opencv_optical_camera_to_world":
            raise ValueError(f"{path}: {c['name']}: unsupported pose_convention {c.get('pose_convention')!r}")
        K = np.array([[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]])
        validate_K(K, c["name"], c["width"], c["height"])
        T = validate_se3(c["pose_matrix_4x4"], f"{c['name']}.pose_matrix_4x4")
        cams.append({"name": c["name"], "width": int(c["width"]), "height": int(c["height"]),
                     "K": K.tolist(), "T_world_camera": T.tolist(),
                     "source_camera_name": c.get("source_camera_name")})
    reg = d.get("robot_base_registration") or {}
    return {"cameras": cams, "provenance": {
        "cameras_json": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
        "calibration_status": d.get("calibration_status"),
        "source_calibration_status": d.get("source_calibration_status"),
        "registration_status": reg.get("status"),
        "registration_independently_validated": reg.get("candidate_independently_validated"),
        "frame": "world = robot base_link"}}


def load_episode(episode_dir: str | Path, measurements_dir: str | Path | None = None) -> dict:
    """Recorded robot state for one real episode, aligned to its RGB-D frames.

    ``measurements.npz`` (50 Hz) marks the samples that were selected as RGB-D
    frames with ``rgbd_frame_index >= 0``; image ``rgb/cam_NNN/frame_{f:06d}.png``
    belongs to the sample with ``rgbd_frame_index == f``.
    """
    ep = Path(episode_dir)
    md = Path(measurements_dir) if measurements_dir else ep.parent.parent / "real_robot_measurements" / ep.name
    npz = md / "measurements.npz"
    if not npz.is_file():
        raise FileNotFoundError(f"{npz} not found (pass measurements_dir)")
    m = np.load(npz)
    sel = np.flatnonzero(m["rgbd_frame_index"] >= 0)
    frames = m["rgbd_frame_index"][sel].astype(int)
    if not (np.diff(frames) == 1).all() or frames[0] != 0:
        raise ValueError(f"{npz}: rgbd_frame_index is not 0..N-1 consecutive")
    tool = None
    tj = ep / "metadata" / "robot_tool.json"
    if tj.is_file():
        tool = json.loads(tj.read_text())
    return {"episode_dir": ep, "measurements": npz, "sha256": hashlib.sha256(npz.read_bytes()).hexdigest(),
            "frames": frames, "sample_index": sel, "timestamp_s": m["timestamp_s"][sel],
            "ee_position_m": m["ee_position_m"][sel], "ee_rotvec_rad": m["ee_rotvec_rad"][sel],
            "force_N": m["force_N"][sel], "tool": tool}


def frame_paths(episode_dir: str | Path, camera: str, frame: int) -> dict:
    ep = Path(episode_dir)
    name = f"frame_{int(frame):06d}"
    return {"rgb": ep / "rgb" / camera / f"{name}.png", "depth": ep / "depth_npy" / camera / f"{name}.npy",
            "mask": ep / "mask" / camera / f"{name}.png"}
