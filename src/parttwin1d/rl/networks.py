"""Asymmetric actor-critic: NatureCNN visual actor (rgb + proprio), privileged-state MLP critic.

Adapted from ManiSkill 3.0.1 ``examples/baselines/ppo/ppo_rgb.py`` (Apache-2.0, (c) Hillbot / ManiSkill
authors): NatureCNN encoder, orthogonal ``layer_init``, state-independent log-std Gaussian. Changes: separate
actor and critic input paths and parameters (the critic never shares features with the actor), a 22-d
proprio branch, the critic on privileged simulator state only.

Action convention (upstream "clipped Gaussian"): the policy samples ``raw ~ N(mu, sigma)``; PPO stores
``raw`` and ``log N(raw)``; the environment executes ``clip(raw, -1, 1)``. Evaluation / export use the
deterministic bounded mean ``clip(mu, -1, 1)``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def layer_init(layer, std=math.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class NatureCNN(nn.Module):
    def __init__(self, in_channels: int = 9, image_size: int = 84, feature_size: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            layer_init(nn.Conv2d(in_channels, 32, 8, 4, 0)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, 2, 0)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, 1, 0)), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            n = self.cnn(torch.zeros(1, in_channels, image_size, image_size)).shape[1]
        self.fc = nn.Sequential(layer_init(nn.Linear(n, feature_size)), nn.ReLU())
        self.n_flatten = n

    def forward(self, rgb_uint8):
        x = rgb_uint8.permute(0, 3, 1, 2).float() / 255.0  # [B,H,W,9] uint8 -> [B,9,H,W] in [0,1]
        return self.fc(self.cnn(x))


class VisualActor(nn.Module):
    """``views`` cameras: rgb [B,H,W,S*3V] (channel = s*3V + v*3 + c, oldest frame first). One NatureCNN per view
    (``encoder`` = view 0, ``extra_encoders`` = views 1..V-1; separate weights, the viewpoints differ), features
    concatenated with the proprio branch. ``views = 1`` is the original single-camera actor (same parameters)."""

    def __init__(self, proprio_dim: int = 22, act_dim: int = 3, frame_stack: int = 3, image_size: int = 84,
                 init_log_std: float = -0.5, views: int = 1):
        super().__init__()
        self.views, self.frame_stack = int(views), int(frame_stack)
        self.encoder = NatureCNN(3 * frame_stack, image_size)
        if self.views > 1:
            self.extra_encoders = nn.ModuleList(NatureCNN(3 * frame_stack, image_size) for _ in range(self.views - 1))
        self.proprio = nn.Sequential(layer_init(nn.Linear(proprio_dim, 64)), nn.ReLU())
        self.head = nn.Sequential(layer_init(nn.Linear(256 * self.views + 64, 256)), nn.ReLU(),
                                  layer_init(nn.Linear(256, 256)), nn.ReLU(), layer_init(nn.Linear(256, act_dim), std=0.01))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def split_views(self, rgb):
        """[B,H,W,S*3V] -> V tensors [B,H,W,S*3] (each oldest frame first)."""
        if self.views == 1:
            return [rgb]
        B, H, W, _ = rgb.shape
        x = rgb.reshape(B, H, W, self.frame_stack, self.views, 3)
        return [x[:, :, :, :, v].reshape(B, H, W, self.frame_stack * 3) for v in range(self.views)]

    def forward(self, rgb, proprio):
        encs = [self.encoder] + (list(self.extra_encoders) if self.views > 1 else [])
        feats = [enc(x) for enc, x in zip(encs, self.split_views(rgb))]
        return self.head(torch.cat(feats + [self.proprio(proprio)], -1))


class StateActor(nn.Module):
    """Diagnostic only (state-debug runs): actor on the privileged state. Never a main-experiment result."""

    def __init__(self, obs_dim: int, act_dim: int = 3, init_log_std: float = -0.5):
        super().__init__()
        self.head = nn.Sequential(layer_init(nn.Linear(obs_dim, 256)), nn.ReLU(), layer_init(nn.Linear(256, 256)),
                                  nn.ReLU(), layer_init(nn.Linear(256, act_dim), std=0.01))
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def forward(self, state):
        return self.head(state)


class Critic(nn.Module):
    def __init__(self, obs_dim: int):
        super().__init__()
        self.net = nn.Sequential(layer_init(nn.Linear(obs_dim, 256)), nn.ReLU(), layer_init(nn.Linear(256, 256)),
                                 nn.ReLU(), layer_init(nn.Linear(256, 1), std=1.0))

    def forward(self, state):
        return self.net(state)[..., 0]


class AsymmetricAgent(nn.Module):
    def __init__(self, critic_dim: int, *, proprio_dim: int = 22, act_dim: int = 3, frame_stack: int = 3,
                 image_size: int = 84, init_log_std: float = -0.5, state_debug: bool = False, views: int = 1):
        super().__init__()
        self.state_debug = state_debug
        self.views = int(views)
        self.actor = StateActor(critic_dim, act_dim, init_log_std) if state_debug else \
            VisualActor(proprio_dim, act_dim, frame_stack, image_size, init_log_std, views)
        self.critic = Critic(critic_dim)

    def actor_mean(self, actor_obs, critic_obs=None):
        if self.state_debug:
            return self.actor(critic_obs)
        return self.actor(actor_obs["rgb"], actor_obs["proprio"])

    def dist(self, actor_obs, critic_obs=None):
        mu = self.actor_mean(actor_obs, critic_obs)
        return torch.distributions.Normal(mu, self.actor.log_std.exp().expand_as(mu))

    def value(self, critic_obs):
        return self.critic(critic_obs)

    @torch.no_grad()
    def act(self, actor_obs, critic_obs, deterministic: bool = False):
        d = self.dist(actor_obs, critic_obs)
        raw = d.mean if deterministic else d.sample()
        return raw, d.log_prob(raw).sum(-1), self.critic(critic_obs)

    def evaluate(self, actor_obs, critic_obs, raw_action):
        d = self.dist(actor_obs, critic_obs)
        return d.log_prob(raw_action).sum(-1), d.entropy().sum(-1), self.critic(critic_obs)
