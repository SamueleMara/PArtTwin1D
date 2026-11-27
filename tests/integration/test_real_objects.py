"""Every real object asset with the real Doosan rig: replay the recorded robot motion under physics.

Opt-in PARTTWIN_RUN_GPU_TESTS=1; needs the dataset + asset drive (SKIPPED otherwise).
The part is free (estimated hinge physics, contact pad from the recorded tool path); its motion
is a prediction compared with the reconstruction's joint trajectory.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import ROOT, requires_gpu

SSD = Path("/media/samuelemara/Extreme SSD/Samuele")
MEAS = SSD / "Backup_09_10_26/Sapien/output/real_robot_measurements"
ASSETS = SSD / "results_11_10_26/ours_phase45_cautious_real_v2_sim_assets"
pytestmark = [requires_gpu, pytest.mark.physx, pytest.mark.skipif(not ASSETS.is_dir(), reason="asset drive not mounted")]
# measured: mean |err| fridge 0.014 rad, light blue drawer 0.010 m, matchbox 0.024 rad, suitcase 0.020 rad
REPRODUCED = {"red_fridge": 0.03, "light_blue_box": 0.03, "matchbox": 0.04, "orange_suitecase": 0.04}

SCRIPT = """
import json, sys
from parttwin1d.config import load_config
from parttwin1d.sim.replay import compare_to_trajectory, replay_recorded_ee
o, meas, traj = sys.argv[1:4]
res = replay_recorded_ee(load_config(f"configs/real/{o}_doosan.yaml"), meas)
c = compare_to_trajectory(res, traj)
c["track_max"] = float(res["robot_track_err_rad"].max())
print("RESULT_JSON " + json.dumps(c))
"""


def _replay(o):
    r = subprocess.run([sys.executable, "-c", SCRIPT, o, str(MEAS / f"final_{o}_episode_000000/measurements.npz"),
                        str(ASSETS / o / f"final_{o}_episode_000000/joint_trajectory.csv")],
                       capture_output=True, text=True, timeout=900, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return json.loads(line[-1][len("RESULT_JSON "):])


@pytest.mark.parametrize("obj", sorted(REPRODUCED))
def test_replayed_robot_motion_moves_the_part_like_the_recording(obj):
    c = _replay(obj)
    assert c["mean_abs_err_rad"] < REPRODUCED[obj], c   # rad or m (prismatic)
    assert abs(c["sim_after_hold"] - c["rec_end"]) < 0.05, c
    assert c["track_max"] < 0.06, c                     # the robot is never jammed


def test_black_box_reconstruction_is_flagged_inconsistent():
    import yaml

    pa = yaml.safe_load((ROOT / "examples/real/black_box_ep0/physics.yaml").read_text())["assumptions"]
    cc = pa["contact_calibration"]
    assert cc["applied"] is False and "does not match the tool path" in cc["reason"]
