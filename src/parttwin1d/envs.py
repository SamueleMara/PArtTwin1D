"""Importing this module registers ``PArtTwin-v1`` with ManiSkill / gymnasium.

    import gymnasium as gym
    import parttwin1d.envs  # noqa: F401
    env = gym.make("PArtTwin-v1", config_path="configs/examples/hinged_box_panda.yaml", num_envs=8,
                   sim_backend="physx_cuda", obs_mode="state")
"""
from .sim.env import ENV_ID, register_env

register_env()

__all__ = ["ENV_ID", "register_env"]
