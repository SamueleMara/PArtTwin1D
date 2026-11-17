"""REAL Doosan M0609 + real camera rig (ManiSkill sensor cameras). No mocks.

Opt-in:  PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/integration/test_real_rig.py
The dataset tests also need the real episode (default: the Extreme SSD path below,
override with PARTTWIN_REAL_EPISODE); they are SKIPPED when it is not mounted.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import HINGED, ROOT, requires_gpu

pytestmark = [requires_gpu, pytest.mark.physx]
REAL_CFG = ROOT / "configs" / "real" / "final_rig_doosan.yaml"
EPISODE = Path(os.environ.get("PARTTWIN_REAL_EPISODE", "/media/samuelemara/Extreme SSD/Samuele/Backup_09_10_26/"
                              "Sapien/output/real/final_red_fridge_episode_000000"))
needs_data = pytest.mark.skipif(not (EPISODE / "metadata" / "cameras.json").is_file(),
                                reason=f"real dataset episode not available: {EPISODE}")


@pytest.fixture(scope="module")
def checks():
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_real_rig_checks.py")), "physx_cpu",
                        str(HINGED), str(REAL_CFG)], capture_output=True, text=True, timeout=600, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return json.loads(line[-1][len("RESULT_JSON "):])


def test_sensor_cameras_use_exact_config_K_and_pose(checks):
    assert set(checks["cams"]) == {"front_oblique", "left_high"}
    for name, c in checks["cams"].items():
        assert c["K_err"] < 1e-3, (name, c)   # fx != fy, off-centre cx/cy kept
        assert c["E_err"] < 1e-5, (name, c)   # OpenCV w2c = inv(T_world_camera)
    assert checks["cams"]["left_high"]["rgb_shape"] == [1, 384, 512, 3]


def test_doosan_agent_tool_frames_and_q0(checks):
    assert checks["uid"] == "doosan_m0609_pointed_tip"
    assert {"base_link", "link_6", "ee", "tool_pointed_tip", "tcp"} <= set(checks["links"])
    assert checks["q0_err"] < 1e-5 and checks["n_sensor_cams"] == 3
    assert checks["tcp_offset_err"] < 1e-5  # TCP = ee + 0.1876174 m along ee +Z (calibrated tool)


def test_ik_round_trip(checks):
    assert checks["ik_ok"] and checks["ik_pos_err"] < 1e-5 and checks["ik_rot_err"] < 1e-5
    assert checks["ik_in_sim_err"] < 1e-4


@needs_data
def test_import_real_reproduces_committed_config(tmp_path):
    out = tmp_path / "rig.yaml"
    r = subprocess.run([sys.executable, "-m", "parttwin1d.cli", "import-real", "--episode", str(EPISODE),
                        "--out", str(out)], capture_output=True, text=True, timeout=600, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    strip = lambda t: [ln for ln in t.splitlines() if not ln.lstrip().startswith(("#", "urdf:", "ply:"))]  # noqa: E731
    if EPISODE.name == "final_red_fridge_episode_000000":
        assert strip(out.read_text()) == strip(REAL_CFG.read_text())


@needs_data
def test_real_check_robot_matches_measured_depth(tmp_path):
    r = subprocess.run([sys.executable, "-m", "parttwin1d.cli", "real-check", "--config", str(REAL_CFG),
                        "--episode", str(EPISODE), "--frames", "144", "192", "--out", str(tmp_path)],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rep = json.loads((tmp_path / "real_check.json").read_text())
    s = rep["summary"]
    assert rep["ik"]["max_pos_err_m"] < 1e-5 and rep["ik"]["max_dq_between_frames_rad"] < 0.05
    assert s["registered"]["compared_px"] > 10000
    assert s["registered"]["within_5cm"] > 0.8, s            # measured on this episode: 0.87-0.9
    assert s["control_shifted"]["within_5cm"] < s["registered"]["within_5cm"] - 0.1, s
    assert s["branch_check"] == "configured branch supported", s
    assert len(list(tmp_path.glob("overlay_cam_*_frame_*.png"))) == 6
