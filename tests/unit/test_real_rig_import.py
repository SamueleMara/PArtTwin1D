"""Real-rig import conventions and Doosan helpers (no simulator needed)."""
import json

import numpy as np
import pytest

from parttwin1d.assets.real_rig import load_rig
from parttwin1d.robots.doosan import READY_QPOS, TOOLS, build_urdf, tool_T_ee_tcp, wrap_to_pi, wrist_flip


def _cams(tmp_path, **over):
    T = np.eye(4)
    T[:3, 3] = [0.2, 0.4, 0.4]
    cam = {"name": "cam_000", "source_camera_name": "cam_0", "width": 640, "height": 480, "fx": 501.1, "fy": 501.0,
           "cx": 320.0, "cy": 240.0, "pose_convention": "opencv_optical_camera_to_world", "pose_matrix_4x4": T.tolist()}
    cam.update(over)
    d = {"coordinate_frame": "base_link", "calibration_status": "X_UNVERIFIED", "source_calibration_status": "Y",
         "robot_base_registration": {"status": "X_UNVERIFIED", "candidate_independently_validated": False},
         "cameras": [cam]}
    p = tmp_path / "cameras.json"
    p.write_text(json.dumps(d))
    return p


def test_load_rig_keeps_exact_K_pose_and_status(tmp_path):
    rig = load_rig(_cams(tmp_path))
    c = rig["cameras"][0]
    assert c["K"] == [[501.1, 0.0, 320.0], [0.0, 501.0, 240.0], [0.0, 0.0, 1.0]]
    assert c["T_world_camera"][0][3] == 0.2 and c["width"] == 640
    p = rig["provenance"]
    assert p["calibration_status"] == "X_UNVERIFIED" and p["registration_independently_validated"] is False
    assert len(p["sha256"]) == 64


def test_load_rig_rejects_other_conventions(tmp_path):
    with pytest.raises(ValueError, match="pose_convention"):
        load_rig(_cams(tmp_path, pose_convention="opengl_camera_to_world"))


def test_wrist_flip_is_an_involution_on_the_wrapped_branch():
    q = np.array([-2.38, 0.0, 2.08, 1.55, -1.36, 0.21])
    f = wrist_flip(q)
    assert f[4] == pytest.approx(1.36) and abs(f[3]) <= np.pi and abs(f[5]) <= np.pi
    assert np.allclose(wrap_to_pi(wrist_flip(f) - q), 0, atol=1e-12)
    assert READY_QPOS[4] < 0  # ready keyframe is on the flipped wrist branch (real recordings)


def test_derived_urdf_has_tool_frames_and_explicit_damping(tmp_path):
    text = build_urdf("pointed_tip", cache_dir=tmp_path).read_text()
    assert "package://" not in text and '<link name="ee">' in text and '<link name="tcp">' in text
    assert f'xyz="0 0 {TOOLS["pointed_tip"]["z"]:.7f}"' in text
    assert all("damping=" in tag for tag in text.split("<dynamics")[1:])
    assert tool_T_ee_tcp("pointed_tip")[2, 3] == 0.1876174
