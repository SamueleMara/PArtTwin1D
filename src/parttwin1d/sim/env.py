"""Robot-free ManiSkill 3.0.1 scene holding exactly one articulated URDF object.

* Loaded through ManiSkill's own URDF loader (SAPIEN/PhysX articulation).
* No agent: ``robot_uids="none"``; no dummy robot is instantiated.
* ``render_backend="none"``: all appearance comes from gsplat. PhysX collision
  and inertial records stay intact; only URDF *visual* records are dropped.
* The fixed root pose ``T_world_root`` is applied to the articulation builder
  *before* PhysX/GPU initialization.

ManiSkill 3.0.1 robot-free compatibility (audited in
``third_party/ManiSkill/mani_skill/envs/sapien_env.py`` @ v3.0.1):

=========================  ==================================================
BaseEnv method             Agent dereference / handling here
=========================  ==================================================
``get_state_dict``         ``self.agent.get_controller_state()`` -> overridden
``_get_obs_agent``         ``self.agent.get_proprioception()``  -> overridden
``_step_action(None)``     guarded by ``if self.agent is not None`` (safe)
``reset``                  guarded (safe); ``__init__`` action space guarded
``control_mode``           dereferences agent -> overridden to return None
``_get_obs_with_sensor_data`` / ``_after_reconfigure``  guarded (safe)
``evaluate`` / ``get_info``  no agent use (overridden to report q only)
=========================  ==================================================
"""
from __future__ import annotations

import functools

import numpy as np

from ..geometry.se3 import quat_from_matrix


@functools.lru_cache(maxsize=1)
def _env_class():
    """Define the BaseEnv subclass lazily (no SAPIEN import at package import)."""
    import sapien
    import torch
    from mani_skill.envs.sapien_env import BaseEnv
    from mani_skill.utils.structs.types import SimConfig

    class ArticulatedTwinEnv(BaseEnv):
        # None: any ManiSkill-registered agent (cfg.robot.uid) or "none" (robot-free)
        SUPPORTED_ROBOTS = None
        SUPPORTED_REWARD_MODES = ("none",)
        # Sensor observations (rgb+depth+segmentation, ...) come from the configured
        # calibrated cameras (`_default_sensor_configs`) and need a render backend.
        SUPPORTED_OBS_MODES = ("none", "state", "state_dict", "sensor_data", "any_textures")

        def __init__(self, *, twin_config=None, config_path: str | None = None, keep_visuals: bool = False,
                     collision_proxies: bool = False, viewer_options: dict | None = None,
                     sensor_cameras: bool = True, **kwargs):
            # gym.make / ManiSkill registration needs JSON-serializable kwargs -> config_path
            if twin_config is None:
                if config_path is None:
                    raise ValueError("ArticulatedTwinEnv needs twin_config or config_path")
                from ..config import load_config

                twin_config = load_config(config_path)
            # Must be set before BaseEnv.__init__ (which calls _load_scene).
            self._twin_config = twin_config
            self._keep_visuals = keep_visuals
            self._collision_proxies = collision_proxies
            self._viewer_options = viewer_options or {}
            self._sensor_cameras = sensor_cameras
            self.twin = None
            robot = twin_config.robot
            if robot is not None:
                kwargs.setdefault("control_mode", robot.control_mode)
                if robot.uid.startswith("doosan"):
                    from ..robots import register_all

                    register_all()
            super().__init__(robot_uids=robot.uid if robot is not None else "none", **kwargs)

        @property
        def _default_sim_config(self):
            s = self._twin_config.sim
            return SimConfig(sim_freq=s.sim_freq, control_freq=s.control_freq)

        @property
        def _default_sensor_configs(self):
            # The config's calibrated cameras (e.g. the real rig) as ManiSkill sensor
            # cameras: exact K (fx, fy, cx, cy) and pose. Rendered only when a render
            # backend is enabled (obs_mode with rgb/depth/segmentation); unused otherwise.
            if not self._sensor_cameras:
                return []
            from mani_skill.sensors.camera import CameraConfig

            return [CameraConfig(uid=c.name, pose=sapien_pose_from_c2w(c.T_world_camera), width=c.width,
                                 height=c.height, intrinsic=c.K, near=0.01, far=20.0, shader_pack="default")
                    for c in self._twin_config.cameras]

        @property
        def _default_human_render_camera_configs(self):
            return []

        @property
        def _default_viewer_camera_configs(self):
            # ManiSkill's own viewer (render_human -> sapien_utils.create_viewer)
            # takes its shader pack from this config; the Gaussian viewer passes
            # the generated compositing pack (parttwin1d.viewer.sapien_shader).
            from mani_skill.render.shaders import ShaderConfig
            from mani_skill.sensors.camera import CameraConfig

            o = self._viewer_options
            if not o.get("shader_pack"):
                return super()._default_viewer_camera_configs
            return CameraConfig(
                uid="viewer", pose=o.get("pose", sapien.Pose([0, 0, 1])), width=int(o.get("width", 1280)),
                height=int(o.get("height", 800)), fov=float(o.get("fov", 1.0)), near=float(o.get("near", 0.01)),
                far=float(o.get("far", 100.0)),
                shader_config=ShaderConfig(shader_pack=str(o["shader_pack"]), texture_names={"Color": ["rgb"]}))

        @property
        def control_mode(self):
            return self.agent.control_mode if self.agent is not None else None

        def _load_agent(self, options, initial_agent_poses=None, build_separate=False):
            robot = self._twin_config.robot
            if robot is not None:
                # explicit robot root pose, applied when ManiSkill builds the agent
                T = robot.T_world_base
                initial_agent_poses = sapien.Pose(p=T[:3, 3].tolist(), q=quat_from_matrix(T[:3, :3]).tolist())
            super()._load_agent(options, initial_agent_poses, build_separate)
            if robot is None:
                assert self.agent is None, "robot-free scene must not create an agent"

        def _load_scene(self, options):
            cfg = self._twin_config
            loader = self.scene.create_urdf_loader()
            loader.fix_root_link = bool(cfg.fixed_base)
            loader.name = "parttwin_object"
            # The moving part vs its own body is modelled by the joint stops, not by collision: the
            # estimated boxes of a closed lid / drawer / handle overlap the body's walls, and with
            # self-collision PhysX ejects the part at the first step. Robot <-> object contact is unaffected.
            loader.disable_self_collisions = True
            parsed = loader.parse(str(cfg.urdf))
            builders = parsed["articulation_builders"]
            if len(builders) != 1 or parsed["actor_builders"]:
                raise ValueError(
                    f"{cfg.urdf}: expected exactly one articulation and no free rigid "
                    f"bodies, got {len(builders)} articulation(s), "
                    f"{len(parsed['actor_builders'])} actor(s)")
            builder = builders[0]
            if not self._keep_visuals:
                for lb in builder.link_builders:
                    lb.visual_records.clear()
            if self._collision_proxies:
                add_collision_proxy_visuals(builder)
            T = cfg.T_world_root
            builder.initial_pose = sapien.Pose(p=T[:3, 3].tolist(), q=quat_from_matrix(T[:3, :3]).tolist())
            self.twin = builder.build(name="parttwin_object", fix_root_link=cfg.fixed_base)
            # Passive joint dynamics (the "free" drive, restored by ArticulationDriver
            # after PD use):
            # * URDF <dynamics damping> c only: SAPIEN's loader drive, stiffness 0,
            #   damping c (viscous, as before).
            # * URDF <dynamics friction> F > 0 (Coulomb torque / force): a velocity
            #   drive to 0 with damping COULOMB_STICK_DAMPING capped at F — the PhysX
            #   solver integrates it implicitly, so the joint sticks while the load is
            #   below F and slides against a constant F above it. The viscous c is then
            #   moved to PhysX damping of the child link (lambda = c / I_axis, angular
            #   and linear: exact for a link hinged to a fixed parent).
            # PhysX extras are made explicit instead of PhysX's silent 0.05 defaults.
            s = cfg.sim
            lin = {link.name: s.link_linear_damping for link in self.twin.links}
            ang = dict(lin) if s.link_linear_damping == s.link_angular_damping else \
                {link.name: s.link_angular_damping for link in self.twin.links}
            self.coulomb_joints = {}
            from ..assets.urdf import parse_urdf

            udef = parse_urdf(cfg.urdf)
            for j in self.twin.get_active_joints():
                j.set_friction(s.joint_friction)
                uj = udef.joints[j.name]
                if uj.friction > 0:
                    # velocity target: PhysX default 0 (setting it here fails before GPU init)
                    j.set_drive_properties(0.0, COULOMB_STICK_DAMPING, float(uj.friction))
                    child = self.twin.links_map[uj.child]
                    lam = 0.0
                    if uj.damping > 0:
                        lam = uj.damping / _inertia_about_joint_axis(j, child)
                        lin[child.name] += lam
                        ang[child.name] += lam
                    self.coulomb_joints[j.name] = {"friction": float(uj.friction), "viscous": float(uj.damping),
                                                   "child_link_damping_per_s": lam}
            for link in self.twin.links:
                for obj in link._objs:
                    obj.linear_damping = lin[link.name]
                    obj.angular_damping = ang[link.name]
                    # residual overlap of estimated collision boxes (e.g. a tool resting on a part at t=0)
                    # is resolved gently instead of by an impulsive ejection
                    obj.max_depenetration_velocity = MAX_DEPENETRATION_VELOCITY
                    obj.disable_gravity = not s.object_gravity

        def _initialize_episode(self, env_idx, options):
            robot = self._twin_config.robot
            if self.agent is not None:
                T = robot.T_world_base
                self.agent.robot.set_pose(sapien.Pose(p=T[:3, 3].tolist(), q=quat_from_matrix(T[:3, :3]).tolist()))
                rq = robot_initial_qpos(self.agent, robot.initial_qpos)
                rq = torch.as_tensor(rq, dtype=torch.float32, device=self.device)[None].expand(self.num_envs, -1)
                self.agent.reset(rq)
            q0 = initial_qpos(self.twin, self._twin_config.initial_q)
            self.twin.set_qpos(q0)
            self.twin.set_qvel(torch.zeros_like(q0))
            # `joints=` is ManiSkill's recommended form on both CPU and GPU
            # (cached by joint identity in get_joint_target_indices).
            self.twin.set_joint_drive_targets(q0, joints=self.twin.get_active_joints())

        # --- robot-free overrides (BaseEnv dereferences self.agent) ---------------
        def get_state_dict(self):
            if self.agent is not None:
                return super().get_state_dict()
            return self.scene.get_sim_state()

        def _get_obs_agent(self):
            if self.agent is not None:
                return super()._get_obs_agent()
            return dict()

        def _get_obs_extra(self, info):
            return dict(qpos=self.twin.get_qpos(), qvel=self.twin.get_qvel())

        def evaluate(self):
            return dict()

    return ArticulatedTwinEnv


PROXY_RGBA = (0.1, 0.75, 0.75, 1.0)


def add_collision_proxy_visuals(articulation_builder) -> int:
    """Mirror each primitive collision shape as a render shape (debug proxy).

    Proxies make links visible/selectable in the SAPIEN viewer (needed for its
    ArticulationWindow). They are hidden by default by the Gaussian viewer, since
    opaque proxies would occlude the splats inside them. Mesh collisions are
    added from file at their collision scale.
    """
    mat = PROXY_RGBA  # SAPIEN builders accept an RGBA tuple as material
    n = 0
    for lb in articulation_builder.link_builders:
        for r in list(lb.collision_records):
            if r.type == "box":
                lb.add_box_visual(pose=r.pose, half_size=r.scale, material=mat)
            elif r.type == "sphere":
                lb.add_sphere_visual(pose=r.pose, radius=r.radius, material=mat)
            elif r.type == "capsule":
                lb.add_capsule_visual(pose=r.pose, radius=r.radius, half_length=r.length, material=mat)
            elif r.type == "cylinder":
                lb.add_cylinder_visual(pose=r.pose, radius=r.radius, half_length=r.length, material=mat)
            elif r.filename:
                lb.add_visual_from_file(r.filename, pose=r.pose, scale=r.scale, material=mat)
            else:
                continue
            n += 1
    return n


# Damping of the force-limited velocity drive that models URDF Coulomb friction:
# below F / COULOMB_STICK_DAMPING (2 mrad/s at F = 0.2 N·m) the joint is held, above
# it the drive saturates at the friction torque F.
COULOMB_STICK_DAMPING = 100.0
MAX_DEPENETRATION_VELOCITY = 0.1  # m/s, twin links


def _inertia_about_joint_axis(joint, child) -> float:
    """Moment of inertia of ``child`` about ``joint``'s axis (kg·m², SAPIEN: joint x-axis)."""
    lk = child._objs[0]
    jp = joint._objs[0].get_pose_in_child()
    R_j = _rot(jp.q)
    axis = R_j[:, 0]
    cm = lk.cmass_local_pose
    R_c = _rot(cm.q)
    I_com = R_c @ np.diag(np.asarray(lk.inertia, np.float64)) @ R_c.T
    r = np.asarray(cm.p, np.float64) - np.asarray(jp.p, np.float64)
    I = I_com + float(lk.mass) * (r @ r * np.eye(3) - np.outer(r, r))
    val = float(axis @ I @ axis)
    if not val > 0:
        raise ValueError(f"{joint.name}: non-positive inertia about the joint axis ({val})")
    return val


def _rot(q_wxyz) -> np.ndarray:
    w, x, y, z = (float(v) for v in q_wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def sapien_pose_from_c2w(T_cv):
    """SAPIEN/ManiSkill camera pose (x forward, y left, z up) from an OpenCV c2w."""
    import sapien

    R = np.asarray(T_cv, np.float64)[:3, :3]
    R_s = np.stack([R[:, 2], -R[:, 0], -R[:, 1]], axis=1)
    return sapien.Pose(p=np.asarray(T_cv)[:3, 3].tolist(), q=quat_from_matrix(R_s).tolist())


def robot_initial_qpos(agent, spec) -> np.ndarray:
    """Robot q0 from a keyframe name or an explicit list (agent active-joint order)."""
    dof = len(agent.robot.get_active_joints())
    if isinstance(spec, str):
        kf = getattr(agent, "keyframes", {}) or {}
        if spec not in kf:
            raise ValueError(f"robot.initial_qpos: keyframe {spec!r} not defined for {agent.uid}; "
                             f"available: {sorted(kf)}")
        q = np.asarray(kf[spec].qpos, np.float64)
    else:
        q = np.asarray(spec, np.float64)
    if q.shape != (dof,):
        raise ValueError(f"robot.initial_qpos: expected {dof} values for {agent.uid}, got {q.shape}")
    return q


def initial_qpos(articulation, initial_q: dict):
    """q0 per active joint: configured value, else 0 clipped into the limits."""
    import torch

    names = [j.name for j in articulation.get_active_joints()]
    unknown = set(initial_q) - set(names)
    if unknown:
        raise ValueError(f"initial_q has non-active joints {sorted(unknown)}; active: {names}")
    lim = articulation.get_qlimits()  # [B, D, 2]
    q = torch.zeros(lim.shape[:-1], device=lim.device, dtype=lim.dtype)
    for i, n in enumerate(names):
        if n in initial_q:
            q[:, i] = float(initial_q[n])
    lo, hi = lim[..., 0], lim[..., 1]
    finite = torch.isfinite(lo) & torch.isfinite(hi)
    q = torch.where(finite, torch.maximum(torch.minimum(q, hi), lo), q)
    return q


def create_env(cfg, sim_backend: str | None = None, obs_mode: str = "state_dict", keep_visuals: bool = False,
               *, render_backend: str = "none", render_mode: str | None = None, collision_proxies: bool = False,
               viewer_options: dict | None = None):
    """Construct the robot-free scene (num_envs=1).

    Default: physics only (``render_backend="none"``), appearance comes from gsplat.
    The ManiSkill/SAPIEN viewer mode passes ``render_backend="gpu"``,
    ``render_mode="human"`` and the compositing shader pack in ``viewer_options``.
    """
    backend = sim_backend or cfg.sim.backend
    if backend not in ("physx_cpu", "physx_cuda"):
        raise ValueError("sim_backend must be 'physx_cpu' or 'physx_cuda'")
    cls = _env_class()
    return cls(twin_config=cfg, keep_visuals=keep_visuals, collision_proxies=collision_proxies,
               viewer_options=viewer_options, num_envs=1, sim_backend=backend, render_backend=render_backend,
               obs_mode=obs_mode, reward_mode="none", render_mode=render_mode)


# Backwards-compatible name used by the pre-refactor scripts.
def create_articulated_scene(cfg, sim_backend="physx_cpu"):
    return create_env(cfg, sim_backend)


def root_pose_error(env, cfg) -> float:
    """Translation+rotation residual between configured and actual root pose."""
    from ..geometry.se3 import rotation_angle_between, world_from_maniskill_pose

    T = world_from_maniskill_pose(env.twin.root.pose)
    return float(np.linalg.norm(T[:3, 3] - cfg.T_world_root[:3, 3])
                 + rotation_angle_between(T[:3, :3], cfg.T_world_root[:3, :3]))


ENV_ID = "PArtTwin-v1"


def register_env(max_episode_steps: int = 200) -> str:
    """Register the twin env with ManiSkill/gymnasium (idempotent).

        import gymnasium as gym, parttwin1d.envs  # registers on import
        env = gym.make("PArtTwin-v1", config_path="configs/examples/hinged_box_panda.yaml",
                       num_envs=16, sim_backend="physx_cuda", obs_mode="state", render_mode=None)

    This is the same environment class the ManiSkill GUI runs (``parttwin gui``).
    """
    from mani_skill.utils.registration import REGISTERED_ENVS
    from mani_skill.utils.registration import register_env as _register

    if ENV_ID not in REGISTERED_ENVS:
        _register(ENV_ID, max_episode_steps=max_episode_steps)(_env_class())
    return ENV_ID
