"""Velocity-control task variant (configs/rl/red_fridge_task_velocity.yaml): config contract, deployable inputs
(robot state + cam_001 only), TCP velocity controller kinematics, force / rest-to-rest reward terms and success."""
import numpy as np
import pytest
import torch

from .conftest import ROOT, TASK, requires_gpu, run_check

TASK_V = ROOT / "configs" / "rl" / "red_fridge_task_velocity.yaml"


@pytest.fixture(scope="module")
def tasks():
    from parttwin1d.rl.config import load_task

    return load_task(TASK), load_task(TASK_V)


def _diff(a, b, path=()):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in
                (_diff(a.get(k), b.get(k), path + (k,)) if k in a and k in b else ["/".join(path + (k,))])]
    return [] if a == b else ["/".join(path)]


def test_velocity_config_only_changes_control_reward_force_success(tasks):
    from parttwin1d.rl.config import control_mode, resolved

    base, vel = (resolved(t) for t in tasks)
    diffs = _diff(base, vel)
    assert diffs and all(d.split("/")[0] in ("control", "reward", "force", "success") for d in diffs), diffs
    assert control_mode(tasks[0]) == "tcp_delta_position" and control_mode(tasks[1]) == "tcp_velocity"
    assert "mode" not in tasks[0]["control"]  # the position task's resolved config is unchanged


def test_deployment_inputs_robot_state_and_cam001_only(tasks):
    from parttwin1d.rendering.cropped_camera import CropSpec
    from parttwin1d.rl import observations as O
    from parttwin1d.tasks.close_fridge import tcp_rotation

    vel = tasks[1]
    crops = CropSpec.views_from_task(vel)
    assert [c.camera for c in crops] == ["cam_001"]
    assert all(f.startswith(("robot_q", "tcp_", "prev_action")) for f in O.PROPRIO_FIELDS)
    p = O.preprocessing_json(crops, 3, 10, vel["control"]["max_step_m"], tcp_rotation(vel), vel["control"])
    assert p["deployment_inputs"]["camera"] == ["cam_001"]
    assert p["action"]["mode"] == "tcp_velocity" and p["action"]["max_speed_m_s"] == vel["control"]["max_speed_m_s"]
    # the position contract stays byte-identical when no control section is passed
    b = tasks[0]
    assert O.preprocessing_json(crops, 3, 10, b["control"]["max_step_m"], tcp_rotation(b), b["control"]) == \
        O.preprocessing_json(crops, 3, 10, b["control"]["max_step_m"], tcp_rotation(b))


def test_same_reset_manifest_as_position_task(tasks):
    from parttwin1d.tasks.close_fridge import manifest_path

    assert manifest_path(tasks[0], "c") == manifest_path(tasks[1], "c")


def test_controller_json_types(tasks):
    from parttwin1d.rl.train import controller_json

    assert controller_json(tasks[0], 5)["type"] == "tcp_delta_position"
    c = controller_json(tasks[1], 5)
    assert c["type"] == "tcp_velocity" and c["max_speed_m_s"] == 0.10 and "max_step_m" not in c


def test_config_validation(tmp_path):
    from parttwin1d.rl.config import RLConfigError, load_task

    def write(name, text):
        p = tmp_path / name
        p.write_text(f"extends: base.yaml\n{text}")
        return p

    (tmp_path / "base.yaml").write_text(TASK.read_text().replace("twin_config: ../", f"twin_config: {TASK.parent}/../")
                                        .replace("sim_model_record: ../../", f"sim_model_record: {ROOT}/"))
    with pytest.raises(RLConfigError, match="tcp_velocity"):
        load_task(write("a.yaml", "control: {max_speed_m_s: 0.1}\n"))
    with pytest.raises(RLConfigError, match="max_acc_m_s2"):
        load_task(write("b.yaml", "control: {mode: tcp_velocity, max_speed_m_s: 0.1}\n"))
    with pytest.raises(RLConfigError, match="force"):
        load_task(write("c.yaml", "reward: {w_force: 0.1}\n"))
    with pytest.raises(RLConfigError, match="tool_door_threshold_N"):
        load_task(write("d.yaml", "reward: {w_force: 0.1}\nforce: {source: x}\n"))
    with pytest.raises(RLConfigError, match="mode"):
        load_task(write("e.yaml", "control: {mode: joint_torque}\n"))
    with pytest.raises(RLConfigError, match="w_closed_qd"):
        load_task(write("f.yaml", "reward: {w_closed_qd: -1.0}\n"))
    with pytest.raises(RLConfigError, match="cost_cap"):
        load_task(write("g.yaml", "reward: {w_force: 0.1}\nforce: {source: x, tool_door_threshold_N: 15, "
                                  "unintended_threshold_N: 1, cost_cap: 0}\n"))


# ----------------------------------------------------------------------------- controller kinematics (CPU)


@pytest.fixture(scope="module")
def kin():
    from parttwin1d.robots.doosan import build_urdf
    from parttwin1d.robots.tcp_controller import BatchedKinematics

    return BatchedKinematics(build_urdf("pointed_tip"), device="cpu")


def _vctrl(kin, tasks, B=2):
    from parttwin1d.robots.tcp_controller import TcpVelocityConfig, TcpVelocityController
    from parttwin1d.tasks.close_fridge import tcp_rotation

    c = tasks[1]["control"]
    cfg = TcpVelocityConfig(c["max_speed_m_s"], c["max_acc_m_s2"], tuple(map(tuple, tcp_rotation(tasks[1]))),
                            tuple(c["workspace_lo"]), tuple(c["workspace_hi"]), 0.02, c["orientation_gain"])
    m = np.load(next((ROOT / "runs" / "cache").glob("reset_manifest_*.npz"))) if list(
        (ROOT / "runs" / "cache").glob("reset_manifest_*.npz")) else None
    q0 = torch.tensor(m["robot_q"][:B] if m is not None else [[-2.384, -0.0003, 2.0797, 1.5541, -1.3602, 0.2138]] * B,
                      dtype=torch.float64)
    return TcpVelocityController(kin, cfg, B), q0, cfg


def test_velocity_controller_ramp_speed_orientation_and_rest(kin, tasks):
    from parttwin1d.robots.tcp_controller import so3_log

    ctrl, q, cfg = _vctrl(kin, tasks)
    R = ctrl.R.expand(q.shape[0], 3, 3)
    a = torch.tensor([[1.0, 1.0, 1.0], [0.0, -0.5, 0.0]], dtype=torch.float64)
    p_prev, speeds = kin.forward(q)[0][:, :3, 3], []
    for k in range(15):  # 3 policy steps of 5 control steps, measured = reference (ideal tracking)
        if k % 5 == 0:
            clipped = ctrl.begin(q, a)
            assert clipped.tolist() == [True, False]
        r = ctrl.step()
        q = r["q_ref"]
        p = kin.forward(q)[0][:, :3, 3]
        speeds.append(torch.linalg.norm(p - p_prev, dim=-1) / cfg.control_dt)
        p_prev = p
        # resolved rate: J qd_ref reproduces the commanded TCP velocity
        J, _ = kin.jacobian(q - r["qd_ref"] * cfg.control_dt)
        assert torch.allclose((J @ r["qd_ref"][..., None])[:, :3, 0], r["v_cmd"], atol=2e-3)
        assert so3_log(R @ kin.forward(q)[0][:, :3, :3].transpose(1, 2)).norm(dim=-1).max() < 1e-3
        assert bool(r["ik_ok"].all())
    s = torch.stack(speeds)
    # acceleration bound: speed grows by <= max_acc * dt per control step, then saturates at the bound
    assert (s[1:] - s[:-1]).max() <= cfg.max_acc_m_s2 * cfg.control_dt + 1e-4
    assert abs(s[-1, 0] - cfg.max_speed_m_s) < 1e-3 and abs(s[-1, 1] - 0.5 * cfg.max_speed_m_s) < 1e-3
    # zero action: ramp to rest within max_speed / max_acc, then the reference stays put
    ctrl.begin(q, torch.zeros_like(a))
    n_stop = int(np.ceil(cfg.max_speed_m_s / cfg.max_acc_m_s2 / cfg.control_dt))
    for _ in range(n_stop + 2):
        r = ctrl.step()
    # residual: decaying orientation correction only, far below the success rest tolerance (0.02 rad/s)
    assert r["v_cmd"].abs().max() == 0 and r["qd_ref"].abs().max() < 1e-3
    ctrl.reset()
    assert ctrl.v_cmd.abs().max() == 0


def test_velocity_controller_workspace_and_joint_speed(kin, tasks):
    ctrl, q, cfg = _vctrl(kin, tasks)
    ctrl.lo = kin.forward(q)[0][:, :3, 3].min(0).values - 1e-3  # workspace edge 1 mm below the start
    ctrl.begin(q, torch.tensor([[0.0, 0.0, -1.0]] * q.shape[0], dtype=torch.float64))
    for _ in range(10):
        r = ctrl.step()
    assert bool(r["ws_clipped"].any())
    assert (kin.forward(r["q_ref"])[0][:, 2, 3] >= ctrl.lo[2] - 1e-4).all()
    assert (r["qd_ref"].abs() <= kin.vel_limit + 1e-9).all()


# ----------------------------------------------------------------------------- reward / success


def _terms(task, final_qd=0.0, force_cost=0.0, robot_qd=0.0, closed=False, final_door_qd=0.0):
    from parttwin1d.tasks.close_fridge import reward_terms

    t = lambda x, dt=torch.float32: torch.tensor([x], dtype=dt)  # noqa: E731
    z3 = torch.zeros(1, 3)
    return reward_terms(task, e_prev=t(0.5), e_now=t(0.5), pot_prev=t(0.5), pot_now=t(0.5),
                        closed_prev=t(closed, torch.bool), closed_now=t(closed, torch.bool),
                        first_success=t(False, torch.bool), a_now=z3, a_prev=z3, force_cost=t(force_cost),
                        unsafe=t(False, torch.bool), final_qd=t(final_qd), robot_qd=t(robot_qd),
                        final_door_qd=t(final_door_qd))[1]


def test_final_joint_speed_and_force_terms(tasks):
    base, vel = tasks
    rw = vel["reward"]
    # position task: rest-to-rest terms absent, rewards unchanged
    assert not {"final_qd", "closed_qd", "final_door_qd"} & set(_terms(base, 0.3, 0, 0.2, True, 0.1))
    t = _terms(vel, 0.3, 2.0, robot_qd=0.2, closed=False, final_door_qd=0.1)
    assert t["final_qd"].item() == pytest.approx(-rw["w_final_qd"] * 0.3)
    assert t["force"].item() == pytest.approx(-rw["w_force"] * 2.0)
    assert t["closed_qd"].item() == 0  # robot speed is free while the door is still open
    assert t["final_door_qd"].item() == pytest.approx(-rw["w_final_door_qd"] * 0.1)
    assert _terms(vel, robot_qd=0.2, closed=True)["closed_qd"].item() == pytest.approx(-rw["w_closed_qd"] * 0.2)
    z = _terms(vel)
    assert z["final_qd"].item() == 0 and z["closed_qd"].item() == 0 and z["final_door_qd"].item() == 0


def test_success_needs_robot_at_rest():
    from parttwin1d.tasks.close_fridge import SuccessTracker

    z = torch.zeros(1)
    tr = SuccessTracker(1, 2, 0.035, 0.05, "cpu", robot_qd_tol=0.02)
    for _ in range(4):
        first, ok = tr.update(z, z, z, torch.tensor([0.1]))
        assert not ok.item() and not first.item()
    tr.update(z, z, z, torch.tensor([0.01]))
    first, _ = tr.update(z, z, z, torch.tensor([0.01]))
    assert first.item()
    # no robot tolerance (position task): robot speed ignored, as before
    tr2 = SuccessTracker(1, 1, 0.035, 0.05, "cpu")
    assert tr2.update(z, z, z, torch.tensor([5.0]))[0].item()


# ----------------------------------------------------------------------------- physics (subprocess)


@requires_gpu
def test_velocity_physics_gpu():
    r = run_check("velocity")
    _check_physics(r)


@requires_gpu
def test_velocity_physics_cpu():
    r = run_check("velocity_cpu")
    _check_physics(r)


def _check_physics(r):
    sc = r["scripted"]
    assert all(sc["success"]), sc
    assert max(sc["final_robot_qd"]) < 0.05, sc            # rest-to-rest: robot at rest at success
    assert all(sc["release"]["closed_after_dwell"]), sc
    assert sum(r["free_speed_m_s"][-1]) / len(r["free_speed_m_s"][-1]) == pytest.approx(r["commanded_speed_m_s"], rel=0.1)
    assert r["rot_err_rad"] < 0.01
    assert r["robot_qd_after_stop"][-1] < 0.02
