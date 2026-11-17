"""REAL Franka Panda (ManiSkill agent 'panda') sharing PhysX with the twin. No mocks.

Opt-in:  PARTTWIN_RUN_GPU_TESTS=1 python -m pytest -v tests/integration/test_robot.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.conftest import ROOT, requires_gpu

pytestmark = [requires_gpu, pytest.mark.physx]
CFG = ROOT / "configs" / "examples" / "hinged_box_panda.yaml"


def run(script, backend):
    r = subprocess.run([sys.executable, str(Path(__file__).with_name(script)), backend, str(CFG)],
                       capture_output=True, text=True, timeout=600, cwd=ROOT)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT_JSON ")]
    assert r.returncode == 0 and line, f"rc={r.returncode}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    res = json.loads(line[-1][len("RESULT_JSON "):])
    out = ROOT / "outputs" / "test_artifacts"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{script.strip('_').replace('.py', '')}_{backend}.json").write_text(json.dumps(res, indent=2))
    return res


@pytest.fixture(scope="module", params=["physx_cpu", "physx_cuda"])
def backend(request):
    return request.param


@pytest.fixture(scope="module")
def checks(backend):
    return run("_robot_checks.py", backend)


def test_panda_loaded_at_configured_base(checks):
    assert checks["uid"] == "panda" and checks["control_mode"] == "pd_joint_pos" and checks["dof"] == 9
    assert checks["action_joints"][-1] == "panda_finger_joint1" and len(checks["action_joints"]) == 8
    assert max(checks["base_pose_err"]) < 1e-5
    assert checks["q0_vs_rest"] < 1e-5
    assert checks["obs_agent"] == ["qpos", "qvel"]
    assert checks["snapshot_robot_links"] >= 10 and checks["snapshot_json_robot"]


def test_pd_joint_control_and_gripper_scaling(checks):
    assert checks["hold_2s_max_drift"] < 1e-3
    assert checks["pd_arm_err"] < 2e-3
    assert max(abs(v) for v in checks["gripper_closed"]) < 1e-3
    assert all(abs(v - 0.03) < 1e-3 for v in checks["gripper_0p03"])  # normalized gripper action mapped correctly


def test_kinematic_teleport_holds(checks):
    assert checks["kinematic_err"] < 1e-6
    assert checks["post_teleport_drift"] < 1e-3
    assert abs(checks["door_untouched"]) < 1e-6


def test_robot_pushes_door_through_contact(backend):
    res = run("_robot_push.py", backend)
    assert res["door_before_push"] < 1e-4                      # approach does not touch the door
    assert res["door_after_push"] > 0.5                        # pushing opens it (contact only)
    traj = res["door_traj"]
    assert all(b >= a - 1e-3 for a, b in zip(traj, traj[1:]))  # monotonic opening
    assert res["door_after_push"] <= res["door_limits"][1] + 1e-3
