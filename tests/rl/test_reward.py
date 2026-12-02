"""T14 (+T04): reward / success / termination semantics; scripted physical-contact closure and release."""
import pytest
import torch

from .conftest import TASK, requires_gpu, run_check


@pytest.fixture(scope="module")
def task():
    from parttwin1d.rl.config import load_task

    return load_task(TASK)


def _r(task, e_prev, e_now, closed_prev=False, closed_now=False, first=False, pot_prev=0.5, pot_now=0.5,
       a=(0, 0, 0), a_prev=(0, 0, 0)):
    from parttwin1d.tasks.close_fridge import reward_terms

    t = lambda x, dt=torch.float32: torch.tensor([x], dtype=dt)  # noqa: E731
    return reward_terms(task, e_prev=t(e_prev), e_now=t(e_now), pot_prev=t(pot_prev), pot_now=t(pot_now),
                        closed_prev=t(closed_prev, torch.bool), closed_now=t(closed_now, torch.bool),
                        first_success=t(first, torch.bool), a_now=torch.tensor([a], dtype=torch.float32),
                        a_prev=torch.tensor([a_prev], dtype=torch.float32), force_cost=t(0.0), unsafe=t(False, torch.bool))


def test_closing_rewarded_opening_penalized(task):
    close, _ = _r(task, 0.6, 0.5)
    hold, _ = _r(task, 0.5, 0.5)
    open_, _ = _r(task, 0.5, 0.6)
    assert close > hold > open_
    assert float(close - hold) == pytest.approx(task["reward"]["w_progress"] * 0.1, rel=1e-5)


def test_reach_shaping_gated_when_closed(task):
    _, t_open = _r(task, 0.5, 0.5, pot_prev=0.2, pot_now=0.6)
    _, t_closed = _r(task, 0.0, 0.0, closed_prev=True, closed_now=True, pot_prev=0.6, pot_now=0.2)
    assert float(t_open["reach"]) > 0 and float(t_closed["reach"]) == 0.0


def test_success_once_and_transient_insufficient():
    from parttwin1d.tasks.close_fridge import SuccessTracker

    tr = SuccessTracker(1, hold_steps=5, q_tol=0.035, qd_tol=0.05, device="cpu")
    z = lambda v: torch.tensor([v])  # noqa: E731
    firsts = []
    seq = [0.01, 0.01, 0.01, 0.5, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]  # transient reopening at step 3
    for e in seq:
        f, _ = tr.update(z(e), z(0.0), z(e))
        firsts.append(bool(f))
    assert firsts.index(True) == 8 and sum(firsts) == 1  # 5 consecutive after the excursion, reported once
    tr2 = SuccessTracker(1, 5, 0.035, 0.05, "cpu")
    for k in range(5):
        f, _ = tr2.update(z(0.01), z(0.0), z(0.2 if k == 2 else 0.01))  # substep excursion breaks the hold
    assert not bool(f)
    tr3 = SuccessTracker(1, 5, 0.035, 0.05, "cpu")
    for k in range(6):
        f, _ = tr3.update(z(0.01), z(0.2), z(0.01))  # still moving fast: not stable
    assert not bool(f)


def test_success_bonus_and_time_penalty(task):
    win, t = _r(task, 0.01, 0.01, closed_prev=True, closed_now=True, first=True)
    assert float(t["success"]) == pytest.approx(task["reward"]["w_success"])
    assert float(t["time"]) == pytest.approx(-task["reward"]["w_time"])
    _, t2 = _r(task, 0.5, 0.5, a=(1, 0, 0), a_prev=(-1, 0, 0))
    assert float(t2["smooth"]) == pytest.approx(-task["reward"]["w_smooth"] * 4 / 3)


@requires_gpu
def test_scripted_contact_closure_and_release():
    r = run_check("task")["scripted"]
    assert sum(r["success"]) >= 7, r
    assert all(r["release"]["closed_after_dwell"]) and not any(r["release"]["tool_door_contact_after_retract"])


@requires_gpu
def test_timeout_is_truncation():
    r = run_check("task")
    assert r["truncated_at_step"] == r["horizon"] and not r["terminated_with_zero_action"]
