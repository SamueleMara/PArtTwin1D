"""T03: TCP kinematics / controller (FK vs pinocchio, single delta, norm bound, workspace, IK failure, tracking)."""
import numpy as np
import pytest
import torch

from .conftest import requires_gpu, run_check


@pytest.fixture(scope="module")
def kin():
    from parttwin1d.robots.doosan import build_urdf
    from parttwin1d.robots.tcp_controller import BatchedKinematics

    return BatchedKinematics(build_urdf("pointed_tip"), device="cpu")


def test_fk_matches_pinocchio(kin):
    import sapien

    from parttwin1d.robots.doosan import build_urdf

    sc = sapien.Scene()
    ld = sc.create_urdf_loader()
    ld.fix_root_link = True
    art = ld.load(str(build_urdf("pointed_tip")))
    pm = art.create_pinocchio_model()
    it = [l.name for l in art.get_links()].index("tcp")
    Q = np.random.default_rng(0).uniform(-2.5, 2.5, (32, 6))
    T, _, _ = kin.forward(torch.tensor(Q))
    for i, q in enumerate(Q):
        pm.compute_forward_kinematics(q)
        P = pm.get_link_pose(it)
        assert np.abs(sapien.Pose(P.p, P.q).to_transformation_matrix() - T[i].numpy()).max() < 1e-5


def _ctrl(kin, **kw):
    from parttwin1d.robots.tcp_controller import TcpControlConfig, TcpDeltaController

    q0 = torch.tensor([[-2.384, -0.0003, 2.0797, 1.5541, -1.3602, 0.2138]], dtype=torch.float64)
    R = kin.forward(q0)[0][0, :3, :3].numpy()
    cfg = dict(max_step_m=0.01, R_world_tcp=tuple(map(tuple, R)), workspace_lo=(-5, -5, -5), workspace_hi=(5, 5, 5),
               ik_iters=8)
    cfg.update(kw)
    return TcpDeltaController(kin, TcpControlConfig(**cfg)), q0


def test_delta_applied_once_with_norm_bound(kin):
    ctrl, q0 = _ctrl(kin)
    p0 = kin.forward(q0)[0][0, :3, 3]
    for a, expect in (([0.5, 0, 0], [0.005, 0, 0]), ([1, 1, 0], [0.01 / 2 ** 0.5] * 2 + [0])):
        out = ctrl.target(q0, torch.tensor([a], dtype=torch.float64))
        assert torch.allclose(out["p_target"][0] - p0, torch.tensor(expect, dtype=torch.float64), atol=1e-12)
        assert bool(out["ik_ok"][0])
        p_fk = kin.forward(out["q_target"])[0][0, :3, 3]
        assert (p_fk - out["p_target"][0]).norm() < 5e-4
    assert bool(ctrl.target(q0, torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float64))["norm_clipped"][0])


def test_workspace_clip_and_ik_failure(kin):
    p0 = kin.forward(torch.tensor([[-2.384, -0.0003, 2.0797, 1.5541, -1.3602, 0.2138]], dtype=torch.float64))[0][0, :3, 3]
    ctrl, q0 = _ctrl(kin, workspace_hi=tuple((p0 + 0.002).tolist()))
    out = ctrl.target(q0, torch.tensor([[1.0, 0, 0]], dtype=torch.float64))
    assert bool(out["ws_clipped"][0]) and out["p_target"][0, 0] == pytest.approx(float(p0[0]) + 0.002)
    far, q0 = _ctrl(kin, max_step_m=5.0, workspace_lo=(-9, -9, -9), workspace_hi=(9, 9, 9))
    out = far.target(q0, torch.tensor([[1.0, 0, 0]], dtype=torch.float64))  # 5 m away: unreachable
    assert not bool(out["ik_ok"][0]) and torch.equal(out["q_target"], q0)


@requires_gpu
def test_controller_tracking_in_sim():
    """Free-space moves of 7 mm per policy step (70 mm/s): the PD (Kp 1e3, Kd 1e2) lags the held target by a
    constant ~2.5 mm that does not accumulate, and settles once the target stops moving."""
    r = run_check("task")
    errs = r["tracking_err_m"]
    assert max(errs) < 5e-3, errs                     # configured tolerance: half the 10 mm step bound
    assert max(errs[1:]) <= errs[1] + 2e-4, errs       # no accumulation over steps
    assert r["settled_err_m"] < 5e-4, r["settled_err_m"]
