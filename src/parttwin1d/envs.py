"""Importing this module registers ``PArtTwin-v1`` and ``PArtTwinCloseFridge-v1`` with ManiSkill / gymnasium.

    env = gym.make("PArtTwinCloseFridge-v1", task_config_path="configs/rl/red_fridge_task.yaml", num_envs=4,
                   sim_backend="physx_cuda", obs_mode="none", control_mode="pd_joint_pos")
    # low-level 50 Hz env (absolute joint targets); the RL policy level is parttwin1d.rl.vec_env.FridgeVecEnv

    import gymnasium as gym
    import parttwin1d.envs  # noqa: F401
    env = gym.make("PArtTwin-v1", config_path="configs/examples/hinged_box_panda.yaml", num_envs=8,
                   sim_backend="physx_cuda", obs_mode="state")
"""
from .sim.env import ENV_ID, register_env
from .tasks.close_fridge import TASK_ID, register_task

register_env()
register_task()

__all__ = ["ENV_ID", "TASK_ID", "register_env", "register_task"]
