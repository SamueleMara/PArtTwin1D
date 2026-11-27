"""REAL red fridge twin (RigEuler3DGS splats + estimated hinge physics) with the real Doosan rig.

Opt-in: PARTTWIN_RUN_GPU_TESTS=1; the replay needs the dataset + asset drives (SKIPPED otherwise).
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import ROOT, requires_gpu

pytestmark = [requires_gpu, pytest.mark.physx]
CFG = ROOT / "configs" / "real" / "red_fridge_doosan.yaml"
SSD = Path("/media/samuelemara/Extreme SSD/Samuele")
MEAS = SSD / "Backup_09_10_26/Sapien/output/real_robot_measurements/final_red_fridge_episode_000000/measurements.npz"
ASSET = SSD / "results_11_10_26/ours_phase45_cautious_real_v2_sim_assets/red_fridge/final_red_fridge_episode_000000"
needs_data = pytest.mark.skipif(not (MEAS.is_file() and (ASSET / "visual" / "moving.ply").is_file()),
                                reason="red fridge dataset / asset not mounted")


@pytest.fixture(scope="module")
def replay():
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_red_fridge_replay.py")), str(CFG), str(MEAS),
                        str(ASSET / "joint_trajectory.csv")], capture_output=True, text=True, timeout=900, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return json.loads(line[-1][len("RESULT_JSON "):])


@needs_data
def test_hinge_coulomb_friction_installed(replay):
    c = replay["coulomb"]["articulation_joint"]
    assert c["friction"] == 0.2 and c["viscous"] == 0.02 and c["child_link_damping_per_s"] > 0
    stiffness, damping, force_limit = replay["drive"]
    assert stiffness == 0 and damping == 100.0 and abs(force_limit - 0.2) < 1e-6


@needs_data
def test_replayed_push_closes_the_door_like_the_recording(replay):
    c = replay["compare"]
    assert replay["ik_max_pos_err_m"] < 1e-5 and abs(replay["q_start"]) < 1e-3
    assert c["mean_abs_err_rad"] < 0.03, c       # measured 0.014
    assert c["max_abs_err_rad"] < 0.12, c        # measured 0.077 (start of the push)
    assert abs(c["sim_end"] - c["rec_end"]) < 0.02, c
    assert abs(c["sim_after_hold"] - c["rec_end"]) < 0.02, c  # door stays shut after the robot retracts
    assert replay["track_max"] < 0.05, replay["track_max"]  # robot is not jammed by the door


def test_coulomb_friction_sticks_below_and_slides_above():
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("_coulomb_checks.py")), str(ROOT)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    c = json.loads(line[-1][len("RESULT_JSON "):])
    assert abs(c["0.15"]["dq_first"]) < 2e-3 and abs(c["0.15"]["dq_second"]) < 2e-3, c  # sticks
    assert c["0.25"]["dq_second"] > c["0.25"]["dq_first"] > 0.005, c                     # slides, accelerates
    assert c["0.5"]["dq_first"] > c["0.25"]["dq_first"], c
    assert c["free_drive_restored"][0] == 0 and c["free_drive_restored"][1] == 100.0
    assert abs(c["free_drive_restored"][2] - 0.2) < 1e-6
