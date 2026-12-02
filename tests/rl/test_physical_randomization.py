"""T06 / T07 / T08: randomization supports, reproducibility, inertial consistency, PhysX responses."""
import math

import numpy as np
import pytest

from .conftest import requires_gpu, run_check

IDENT = {"J": 0.3809262324852183, "c": 0.038198055845726685, "friction": 0.0}


def _spec(path):
    from parttwin1d.rl.config import load_dr
    from parttwin1d.sim.domain_randomization import build_spec

    from .conftest import ROOT

    return build_spec(load_dr(ROOT / "configs" / "rl" / path), IDENT)


def test_supports_and_reproducibility():
    from parttwin1d.sim.domain_randomization import PhysicsSampler

    for name in ("physics_informed.yaml", "broad_dr.yaml"):
        spec = _spec(name)
        a = PhysicsSampler(spec, IDENT["J"], 7).sample(4000)
        b = PhysicsSampler(spec, IDENT["J"], 7).sample(4000)
        c = PhysicsSampler(spec, IDENT["J"], 8).sample(10)
        assert [s.sample_id for s in a] == [s.sample_id for s in b] and [s.J for s in a] == [s.J for s in b]
        assert [s.J for s in c] != [s.J for s in a[:10]]
        assert all(spec.J.contains(s.J) and spec.c.contains(s.c) and s.friction == 0 for s in a)
        assert all(math.isclose(s.k, s.J / IDENT["J"]) for s in a)
        J = np.array([s.J for s in a])
        if spec.J.family == "uniform":
            assert J.mean() == pytest.approx((spec.J.low + spec.J.high) / 2, rel=0.02)
        else:
            assert np.log(J).mean() == pytest.approx((math.log(spec.J.low) + math.log(spec.J.high)) / 2, rel=0.03)
    pi, br = _spec("physics_informed.yaml"), _spec("broad_dr.yaml")
    assert pi.J.low == pytest.approx(0.9 * IDENT["J"]) and pi.c.high == pytest.approx(1.2 * IDENT["c"])
    assert br.J.contains(IDENT["J"]) and br.c.contains(IDENT["c"])  # broad covers the identified region


def test_streams_are_independent():
    from parttwin1d.rl.vec_env import _rng

    assert _rng("reset", 1).integers(0, 1 << 30) != _rng("physics", 1).integers(0, 1 << 30)


def test_invalid_inertia_rejected():
    from parttwin1d.sim.domain_randomization import check_inertia

    check_inertia([0.19, 0.19, 0.38])
    with pytest.raises(ValueError):
        check_inertia([0.1, 0.1, 0.5])
    with pytest.raises(ValueError):
        check_inertia([0.1, -0.1, 0.1])


def test_multiplicative_spec_rejects_zero_identified():
    from parttwin1d.sim.domain_randomization import resolve_param

    with pytest.raises(ValueError):
        resolve_param({"family": "uniform", "scale": [0.8, 1.2]}, 0.0, "friction")


@requires_gpu
def test_effective_parameters_and_responses():
    r = run_check("physics")
    assert np.allclose(r["effective_J"], r["requested_J"], rtol=1e-6)
    assert np.allclose(r["effective_c"], r["requested_c"], rtol=1e-6)
    assert all(s == 0 for s in r["stiffness"]) and all(a == [0.0] for a in r["armature"])
    t = r["torque"]
    n = round(0.3 / t["dt"])
    # semi-implicit Euler: the displacement after n steps is (n+1)/n of the continuous solution (+ damping O(c dt / J))
    assert max(t["push_rel_err"]) < 1.0 / n + 2e-3
    assert max(t["coast_lambda_rel_err"]) < 0.02
    assert max(t["rest_drift_rad"]) < 1e-6


@requires_gpu
def test_cpu_matches_gpu_nominal():
    g = run_check("physics")["torque"]
    c = run_check("physics_cpu")
    assert c["push_disp_sim"][0] == pytest.approx(g["push_disp_sim"][0], rel=1e-4)
    assert c["coast_lambda_sim"][0] == pytest.approx(g["coast_lambda_sim"][0], rel=1e-3)
