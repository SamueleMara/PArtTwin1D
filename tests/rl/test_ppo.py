"""T15: GAE with terminal vs timeout bootstrapping and mixed partial resets; action log-prob; finite updates."""
import pytest
import torch

from parttwin1d.rl.rollout_buffer import gae


def _hand_gae(r, v, d, fv, last, g, lam):
    T, B = r.shape
    adv = torch.zeros(T, B)
    for b in range(B):
        a = 0.0
        for t in reversed(range(T)):
            nv = last[b] if t == T - 1 else v[t + 1, b]
            nxt = fv[t, b] if d[t, b] else nv
            delta = r[t, b] + g * nxt - v[t, b]
            a = delta + (0.0 if d[t, b] else g * lam * a)
            adv[t, b] = a
    return adv


def test_gae_matches_hand_computation_mixed_dones():
    g, lam = 0.9, 0.8
    r = torch.tensor([[1.0, 0.5, 0.0], [0.0, 1.0, 2.0], [3.0, 0.0, 1.0], [0.5, 0.5, 0.5]])
    v = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [1.0, 1.1, 1.2]])
    d = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.float32)
    # env1 truncated at t=0 (bootstrap 5.0), env0 terminated at t=1 (0), env2 truncated at t=2 (bootstrap -2)
    fv = torch.zeros(4, 3)
    fv[0, 1], fv[2, 2], fv[3, 1] = 5.0, -2.0, 0.0
    last = torch.tensor([0.3, 0.6, 0.9])
    adv, ret = gae(r, v, d, fv, last, g, lam)
    assert torch.allclose(adv, _hand_gae(r, v, d, fv, last, g, lam), atol=1e-6)
    assert torch.allclose(ret, adv + v)
    # terminated step: no bootstrap at all
    assert adv[1, 0] == pytest.approx(r[1, 0] - v[1, 0])
    # truncated step: bootstraps the final value, not the next episode's reset value
    assert adv[0, 1] == pytest.approx(r[0, 1] + g * 5.0 - v[0, 1])


def test_logprob_on_raw_sample_not_clipped():
    from parttwin1d.rl.networks import AsymmetricAgent

    torch.manual_seed(0)
    ag = AsymmetricAgent(35, state_debug=True)
    co = torch.randn(64, 35)
    raw, logp, _ = ag.act(None, co)
    lp2, _, _ = ag.evaluate(None, co, raw)
    assert torch.allclose(logp, lp2, atol=1e-6)
    d = ag.dist(None, co)
    assert torch.allclose(logp, d.log_prob(raw).sum(-1))
    clipped = raw.clamp(-1, 1)
    sat = (raw.abs() > 1).any(-1)
    if sat.any():
        assert not torch.allclose(d.log_prob(clipped).sum(-1)[sat], logp[sat])


def test_ppo_update_finite_visual():
    from parttwin1d.rl.networks import AsymmetricAgent
    from parttwin1d.rl.ppo import ppo_update
    from parttwin1d.rl.rollout_buffer import RolloutBuffer

    torch.manual_seed(0)
    T, B = 8, 4
    ag = AsymmetricAgent(35)
    opt = torch.optim.Adam(ag.parameters(), lr=3e-4)
    buf = RolloutBuffer(T, B, rgb_shape=(84, 84, 9), proprio_dim=22, critic_dim=35, act_dim=3, device="cpu")
    for t in range(T):
        ao = {"rgb": torch.randint(0, 256, (B, 84, 84, 9), dtype=torch.uint8), "proprio": torch.randn(B, 22)}
        co = torch.randn(B, 35)
        raw, logp, v = ag.act(ao, co)
        buf.add(ao, co, raw, logp, v, torch.randn(B), torch.rand(B) < 0.1, torch.zeros(B))
    adv, ret = buf.compute_gae(torch.zeros(B), 0.99, 0.95)
    before = [p.clone() for p in ag.parameters()]
    st = ppo_update(ag, opt, buf, adv, ret, {"update_epochs": 2, "minibatch_size": 16, "clip_coef": 0.2,
                                             "normalize_advantages": True, "ent_coef": 0.001, "vf_coef": 0.5,
                                             "max_grad_norm": 0.5, "target_kl": None})
    assert all(torch.isfinite(torch.tensor(v)) for k, v in st.items() if isinstance(v, float))
    assert any(not torch.equal(a, b) for a, b in zip(before, ag.parameters()))
    assert all(torch.isfinite(p).all() for p in ag.parameters())
