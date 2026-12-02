"""Robotless torque-response checks of the randomized door dynamics (diagnostic, never in the RL loop).

For each environment b with (J_b, c_b), starting at rest at q0 with the robot parked at its home pose (far
from the fridge, facing +x):

* push:  a known joint torque tau for t_push -> q(t) = q0 + (tau/c) (t - (J/c)(1 - exp(-c t / J)))
* coast: torque removed -> qd(t) = qd(t1) exp(-c t / J)  (decay rate lambda = c / J)
* rest:  zero torque from rest -> q stays (no hidden drive, servo, spring or gravity torque; the asset's COM is
  on the hinge axis)

Relative errors are reported against the closed-form solution of J qdd + c qd = tau; PhysX integrates the
damping drive implicitly, so the expected discrepancy is O(c dt / J).
"""
from __future__ import annotations

import math

import numpy as np

HOME_PARK = [0.0, 0.0, math.pi / 2, 0.0, math.pi / 2, 0.0]


def expected_q(q0, tau, J, c, t):
    J, c = np.asarray(J, np.float64), np.asarray(c, np.float64)
    if np.any(c <= 0):
        return q0 + 0.5 * tau / J * t * t
    return q0 + (tau / c) * (t - (J / c) * (1 - np.exp(-c * t / J)))


def torque_response(env, *, tau: float = 0.05, q0: float = -0.3, t_push: float = 0.3, t_coast: float = 0.3,
                    t_rest: float = 0.3) -> dict:
    """env: CloseFridgeEnv (any backend / num_envs) already built with its physics samples."""
    import torch

    B = env.num_envs
    dt = 1.0 / env._twin_config.sim.sim_freq
    gpu = env.gpu_sim_enabled
    env.reset(options={"door_q": [q0] * B, "robot_q": np.repeat(np.asarray(HOME_PARK)[None], B, 0)})
    J = np.array([s.J for s in env._physics_samples])
    c = np.array([s.c for s in env._physics_samples])
    tw = env.twin

    def run(torque: float, n: int):
        qs, qds = [], []
        f = torch.full((B, tw.max_dof), float(torque), device=env.device)
        for _ in range(n):
            tw.set_qf(f)
            if gpu:
                env.scene.px.gpu_apply_articulation_qf()
            env.scene.step()
            if gpu:
                env.scene._gpu_fetch_all()
            qs.append(tw.get_qpos()[:, 0].double().cpu().numpy())
            qds.append(tw.get_qvel()[:, 0].double().cpu().numpy())
        return np.stack(qs), np.stack(qds)

    n_push, n_coast, n_rest = (int(round(x / dt)) for x in (t_push, t_coast, t_rest))
    qp, qdp = run(tau, n_push)
    qc, qdc = run(0.0, n_coast)
    exp_push = expected_q(q0, tau, J, c, t_push)
    disp_sim, disp_exp = qp[-1] - q0, exp_push - q0
    # coast decay rate from log(qd) slope over the coast window
    t = np.arange(1, n_coast + 1) * dt
    lam = np.array([-np.polyfit(t, np.log(np.maximum(qdc[:, b], 1e-12)), 1)[0] for b in range(B)])
    env.reset(options={"door_q": [q0] * B, "robot_q": np.repeat(np.asarray(HOME_PARK)[None], B, 0)})
    qr, _ = run(0.0, n_rest)
    return {"dt": dt, "tau": tau, "J": J.tolist(), "c": c.tolist(),
            "push_disp_sim": disp_sim.tolist(), "push_disp_expected": disp_exp.tolist(),
            "push_rel_err": (np.abs(disp_sim - disp_exp) / np.abs(disp_exp)).tolist(),
            "coast_lambda_sim": lam.tolist(), "coast_lambda_expected": (c / J).tolist(),
            "coast_lambda_rel_err": (np.abs(lam - c / J) / (c / J)).tolist(),
            "rest_drift_rad": np.abs(qr[-1] - q0).tolist()}
