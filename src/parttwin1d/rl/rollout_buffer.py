"""GPU rollout storage (uint8 images) and GAE with correct timeout bootstrapping.

Per step t (B envs): the observations BEFORE the action, the raw action and its log-probability, V(s_t),
reward r_t, ``done_t`` = terminated or truncated AFTER the action, and ``final_value_t`` =
V(final critic obs) for truncated envs (0 for terminated / not done). Auto-reset makes ``obs_{t+1}`` the
next episode's reset observation for done envs, so its value is never used across a boundary:

    next_v_t = (1 - done_t) V(s_{t+1}) + done_t * final_value_t
    delta_t  = r_t + gamma next_v_t - V(s_t)
    A_t      = delta_t + gamma lambda (1 - done_t) A_{t+1}

At the rollout end V(s_T) is the bootstrap of the (unfinished) last observation. Forced reconfiguration
boundaries happen only at rollout ends, where this bootstrap is the timeout value of the cut episode.
"""
from __future__ import annotations

import torch


class RolloutBuffer:
    def __init__(self, T: int, B: int, *, rgb_shape=None, proprio_dim: int, critic_dim: int, act_dim: int, device):
        self.T, self.B, self.device = T, B, device
        z = lambda *s, dt=torch.float32: torch.zeros(T, B, *s, dtype=dt, device=device)  # noqa: E731
        self.rgb = z(*rgb_shape, dt=torch.uint8) if rgb_shape is not None else None
        self.proprio = z(proprio_dim)
        self.critic = z(critic_dim)
        self.actions = z(act_dim)
        self.logp = z()
        self.values = z()
        self.rewards = z()
        self.dones = z()
        self.final_values = z()
        self.t = 0

    def add(self, actor_obs, critic_obs, raw_action, logp, value, reward, done, final_value):
        t = self.t
        if self.rgb is not None:
            self.rgb[t] = actor_obs["rgb"]
        self.proprio[t] = actor_obs["proprio"]
        self.critic[t] = critic_obs
        self.actions[t] = raw_action
        self.logp[t] = logp
        self.values[t] = value
        self.rewards[t] = reward
        self.dones[t] = done.float()
        self.final_values[t] = final_value
        self.t += 1

    def compute_gae(self, last_value, gamma: float, lam: float):
        return gae(self.rewards, self.values, self.dones, self.final_values, last_value, gamma, lam)

    def minibatches(self, adv, ret, mb_size: int, generator=None):
        N = self.T * self.B
        perm = torch.randperm(N, device=self.device, generator=generator)
        flat = lambda x: x.reshape(N, *x.shape[2:])  # noqa: E731
        data = {"proprio": flat(self.proprio), "critic": flat(self.critic), "actions": flat(self.actions),
                "logp": flat(self.logp), "values": flat(self.values), "adv": flat(adv), "ret": flat(ret)}
        if self.rgb is not None:
            data["rgb"] = flat(self.rgb)
        for s in range(0, N, mb_size):
            idx = perm[s:s + mb_size]
            yield {k: v[idx] for k, v in data.items()}


def gae(rewards, values, dones, final_values, last_value, gamma: float, lam: float):
    """Tensors [T,B]; last_value [B]. Returns (advantages, returns) [T,B]."""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(last_value)
    for t in reversed(range(T)):
        nv = last_value if t == T - 1 else values[t + 1]
        nd = 1.0 - dones[t]
        next_v = nd * nv + dones[t] * final_values[t]
        delta = rewards[t] + gamma * next_v - values[t]
        last = delta + gamma * lam * nd * last
        adv[t] = last
    return adv, adv + values
