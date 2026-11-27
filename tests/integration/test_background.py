"""Static room background (3DGS) wired into the real configs. Opt-in PARTTWIN_RUN_GPU_TESTS=1; needs the data."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import ROOT, requires_gpu

EP = Path("/media/samuelemara/Extreme SSD/Samuele/Backup_09_10_26/Sapien/output/real/final_red_fridge_episode_000000")
PLY = ROOT / "assets/real_objects/static_bg_dual_cam0_cam2_20261123_153949_rigcal/point_cloud/iteration_refit_3000/point_cloud.ply"
pytestmark = [requires_gpu, pytest.mark.physx,
              pytest.mark.skipif(not (EP.is_dir() and PLY.is_file()), reason="real data / background asset not available")]


@pytest.fixture(scope="module")
def checks():
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_background_checks.py")),
                        str(ROOT / "configs/real/final_rig_doosan.yaml"), str(EP)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return json.loads(line[-1][len("RESULT_JSON "):])


def test_background_is_a_static_layer_of_the_config(checks):
    assert checks["has_background"] and checks["full_links"][-1] == "__background__"
    on, off = checks["alpha_on_off"]
    assert on > 0.9 and off < 0.5 * on  # the room fills the view; hidden -> only the object remains


@pytest.mark.parametrize("cam", ["cam_001", "cam_002"])  # the two cameras the background was captured with
def test_background_lines_up_with_the_real_images(checks, cam):
    c = checks["cams"][cam]
    assert max(abs(v) for v in c["shift_px"]) <= 3, c
    assert c["ncc"] > 0.4 and c["ncc"] > c["ncc_wrong_camera"] + 0.15, c


def test_both_mapped_cameras_agree_on_the_placement(checks):
    p = checks["placement"]
    assert p["method"] == "camera_anchor" and p["matches_config"] < 1e-9
    # re-calibrated capture cameras: cam_002 gives the same placement as the anchor cam_001
    assert p["cam_002_disagreement_m"] < 1e-6 and p["cam_002_disagreement_deg"] < 1e-4


def test_red_fridge_rests_on_the_background_table():
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_background_checks.py")),
                        str(ROOT / "configs/real/red_fridge_doosan.yaml"), str(EP), "ground"],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, r.stdout[-3000:] + r.stderr[-3000:]
    g = json.loads(line[-1][len("RESULT_JSON "):])["grounding"]
    assert abs(g["table_z"] - g["support_z"]) < 0.002, g  # fridge lower surface on the table (< 2 mm)
    assert g["max_corner_distance_m"] < 0.003, g
    assert g["normal_error_deg"] < 0.5, g
