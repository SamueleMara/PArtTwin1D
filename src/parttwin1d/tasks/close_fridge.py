"""``PArtTwinCloseFridge-v1``: close the real red fridge door with the Doosan M0609 pointed tool.

The door moves only through robot-object contact in PhysX (its joint is never commanded or
teleported during an episode). This module holds the task-level pieces that do not depend on the
observation pipeline:

* ``DoorGeometry``: hinge, door collision box and the exterior pushing patch (training-only
  geometry for the reaching potential, transported by the live door pose).
* ``reward_terms`` / ``SuccessTracker``: normalized closing progress, gated reaching shaping, stable
  success (held for ``hold_s`` at the policy rate, substep excursions included), time / smoothness
  terms; force and unsafe terms only when the config marks force thresholds as validated.
* ``ContactMonitor``: tool-door / tool-body / robot-link-object contact forces (impulse / dt) with
  peak aggregation over every physics step (500 Hz) or every control step (50 Hz).
* the ManiSkill env class (subclass of the twin env, same loader): per-scene physical parameters
  applied at build time, mask-correct partial resets, the cropped policy camera as its only sensor.
* ``build_reset_manifest``: validated feasible starts (IK + joint limits + contact-free check in PhysX),
  shared by every method and seed.

Low-level semantics: ManiSkill steps at ``control_freq`` (50 Hz) with ``pd_joint_pos`` absolute
targets; the policy wrapper (``rl.vec_env``) holds one TCP-derived target for ``action_repeat``
control steps. ``max_episode_steps`` registered = policy horizon x action repeat (no extra limit
is applied by the wrapper's own env construction, which bypasses gym's TimeLimit).
"""
from __future__ import annotations

import functools
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TASK_ID = "PArtTwinCloseFridge-v1"


# ----------------------------------------------------------------------------- geometry


def _rpy(rpy) -> np.ndarray:
    from ..robots.tcp_controller import _rpy_matrix

    return _rpy_matrix(rpy)


@dataclass
class DoorGeometry:
    T_world_joint: np.ndarray   # joint frame at q = 0 (moving link frame), world; rotation about its +z
    box_center: np.ndarray      # door collision box, moving link frame
    box_R: np.ndarray
    box_size: np.ndarray        # (thickness, width, height) along box x, y, z
    normal: np.ndarray          # outward normal of the pushed face (moving link frame)
    face_point: np.ndarray      # centre of the pushed face
    u_axis: np.ndarray          # width direction, hinge edge -> free edge
    v_axis: np.ndarray          # height direction
    edge0: np.ndarray           # hinge-side edge point at box mid-height on the pushed face
    u_range: tuple              # pushing patch, metres from the hinge edge
    v_range: tuple              # pushing patch, metres from the box mid-height
    q_closed: float
    q_open: float

    @classmethod
    def from_task(cls, task: dict, urdf: str | Path) -> "DoorGeometry":
        root = ET.parse(str(urdf)).getroot()
        j = next(x for x in root.findall("joint") if x.get("name") == task["joint"])
        if j.get("type") != "revolute":
            raise ValueError(f"{task['joint']}: expected a revolute joint, got {j.get('type')}")
        if j.find("parent").get("link") != task["static_link"] or j.find("child").get("link") != task["moving_link"]:
            raise ValueError("joint parent/child do not match task static_link/moving_link")
        ax = [float(v) for v in j.find("axis").get("xyz").split()]
        if not np.allclose(ax, [0, 0, 1]):
            raise ValueError(f"joint axis {ax}: the sim URDF uses +z joint frames")
        o = j.find("origin")
        T = np.eye(4)
        T[:3, :3] = _rpy([float(v) for v in o.get("rpy").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz").split()]
        link = next(x for x in root.findall("link") if x.get("name") == task["moving_link"])
        boxes = [c for c in link.findall("collision") if c.find("geometry/box") is not None]
        if len(boxes) != 1:
            raise ValueError(f"{task['moving_link']}: expected one collision box (door), got {len(boxes)}")
        c = boxes[0]
        co = c.find("origin")
        center = np.array([float(v) for v in co.get("xyz").split()])
        R = _rpy([float(v) for v in co.get("rpy", "0 0 0").split()])
        size = np.array([float(v) for v in c.find("geometry/box").get("size").split()])
        x_b, y_b, z_b = R[:, 0], R[:, 1], R[:, 2]
        # width axis from the hinge (local z through the origin) outwards
        a, b = center + y_b * size[1] / 2, center - y_b * size[1] / 2
        u = y_b if np.linalg.norm(a[:2]) > np.linalg.norm(b[:2]) else -y_b
        # face pushed when closing: outward normal against the closing velocity of the face
        sgn = np.sign(task["q_closed"] - task["q_open_reference"])
        v_close = sgn * np.cross([0, 0, 1.0], center)
        n = x_b if float(x_b @ v_close) < 0 else -x_b
        face = center + n * size[0] / 2
        edge0 = face - u * size[1] / 2
        wf = task["push_region"]["width_fraction"]
        return cls(T, center, R, size, n, face, u, z_b, edge0, (wf[0] * size[1], wf[1] * size[1]),
                   tuple(float(v) for v in task["push_region"]["height_range_m"]), float(task["q_closed"]),
                   float(task["q_open_reference"]))

    # ---- torch, batched
    def _t(self, a, like):
        import torch

        return torch.as_tensor(np.asarray(a), dtype=like.dtype, device=like.device)

    def T_world_moving(self, q):
        """q [B] -> [B,4,4]."""
        import torch

        B = q.shape[0]
        c, s = torch.cos(q), torch.sin(q)
        Rz = torch.zeros(B, 4, 4, dtype=q.dtype, device=q.device)
        Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1] = c, -s, s, c
        Rz[:, 2, 2] = 1
        Rz[:, 3, 3] = 1
        return self._t(self.T_world_joint, q) @ Rz

    def to_local(self, p_world, q):
        T = self.T_world_moving(q)
        R, t = T[:, :3, :3], T[:, :3, 3]
        return ((p_world - t)[:, None, :] @ R)[:, 0]

    def face_coords(self, p_world, q):
        """(u from hinge edge, v from mid-height, w outward from the pushed face) [B] each."""
        pl = self.to_local(p_world, q)
        u = (pl - self._t(self.edge0, pl)) @ self._t(self.u_axis, pl)
        v = (pl - self._t(self.box_center, pl)) @ self._t(self.v_axis, pl)
        w = (pl - self._t(self.face_point, pl)) @ self._t(self.normal, pl)
        return u, v, w

    def region_distance(self, p_world, q):
        """Distance [B] from points to the pushing patch on the door's exterior face."""
        import torch

        u, v, w = self.face_coords(p_world, q)
        du = u - u.clamp(self.u_range[0], self.u_range[1])
        dv = v - v.clamp(self.v_range[0], self.v_range[1])
        return torch.sqrt(du * du + dv * dv + w * w)

    def patch_point(self, q, du=0.0, dv=0.0, standoff=0.0):
        """World point(s) on/outside the patch centre (+du along width, +dv height, +standoff outward)."""
        import torch

        du = torch.as_tensor(du, dtype=q.dtype, device=q.device)
        pl = (self._t(self.edge0, q) + self._t(self.u_axis, q) * (0.5 * (self.u_range[0] + self.u_range[1]) + du)[..., None]
              + self._t(self.v_axis, q) * (0.5 * (self.v_range[0] + self.v_range[1])
                                           + torch.as_tensor(dv, dtype=q.dtype, device=q.device))[..., None]
              + self._t(self.normal, q) * torch.as_tensor(standoff, dtype=q.dtype, device=q.device)[..., None])
        T = self.T_world_moving(q)
        return (T[:, :3, :3] @ pl[..., None])[..., 0] + T[:, :3, 3]

    def normal_world(self, q):
        T = self.T_world_moving(q)
        return T[:, :3, :3] @ self._t(self.normal, q)

    def e(self, q):
        """Normalized closing error |q - q_closed| / |q_open - q_closed|."""
        return (q - self.q_closed).abs() / abs(self.q_open - self.q_closed)

    def to_json(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}


# ----------------------------------------------------------------------------- reward / success


def reward_terms(task: dict, *, e_prev, e_now, pot_prev, pot_now, closed_prev, closed_now, first_success,
                 a_now, a_prev, force_cost, unsafe, final_qd=None, robot_qd=None, final_door_qd=None):
    """Per-term rewards [B] (dict) and their sum. All inputs torch [B] (a_* [B,3]).

    Rest-to-rest terms, each present only when the task configures its weight:
    ``final_qd`` (``reward.w_final_qd``): robot joint speed norm (rad/s) at the LAST step of an episode, 0 elsewhere;
    ``closed_qd`` (``reward.w_closed_qd``): robot joint speed norm at every step while the door is closed;
    ``final_door_qd`` (``reward.w_final_door_qd``): |door joint speed| (rad/s) at the last step, 0 elsewhere.
    """
    r = task["reward"]
    gate = (~closed_prev) & (~closed_now)  # no reaching shaping once the door is closed (allows release)
    terms = {
        "progress": r["w_progress"] * (e_prev - e_now),
        "reach": r["w_reach"] * (pot_now - pot_prev) * gate.to(e_now.dtype),
        "success": r["w_success"] * first_success.to(e_now.dtype),
        "force": -r["w_force"] * force_cost,
        "smooth": -r["w_smooth"] * ((a_now - a_prev) ** 2).mean(-1),
        "unsafe": -r["w_unsafe"] * unsafe.to(e_now.dtype),
        "time": -r["w_time"] * e_now.new_ones(e_now.shape),
    }
    if "w_final_qd" in r:
        terms["final_qd"] = -r["w_final_qd"] * (e_now.new_zeros(e_now.shape) if final_qd is None else final_qd)
    if "w_closed_qd" in r:
        terms["closed_qd"] = -r["w_closed_qd"] * (e_now.new_zeros(e_now.shape) if robot_qd is None
                                                  else robot_qd * closed_now.to(e_now.dtype))
    if "w_final_door_qd" in r:
        terms["final_door_qd"] = -r["w_final_door_qd"] * (e_now.new_zeros(e_now.shape) if final_door_qd is None
                                                          else final_door_qd)
    total = sum(terms.values())
    return total, terms


class SuccessTracker:
    """Stable closure: |q - q_closed| < q_tol and |qd| < qd_tol at the policy boundary, with no substep
    excursion beyond q_tol, for ``hold_steps`` consecutive policy steps. Success is reported once.
    With ``robot_qd_tol`` (rest-to-rest tasks) the robot's max |joint speed| must also stay below it."""

    def __init__(self, num_envs: int, hold_steps: int, q_tol: float, qd_tol: float, device,
                 robot_qd_tol: float | None = None):
        import torch

        self.hold_steps, self.q_tol, self.qd_tol, self.robot_qd_tol = hold_steps, q_tol, qd_tol, robot_qd_tol
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.done = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def update(self, q_err_now, qd_now, q_err_max_substep, robot_qd_max=None):
        ok = (q_err_now < self.q_tol) & (qd_now.abs() < self.qd_tol) & (q_err_max_substep < self.q_tol)
        if self.robot_qd_tol is not None:
            ok &= robot_qd_max < self.robot_qd_tol
        self.count = (self.count + 1) * ok
        first = (self.count >= self.hold_steps) & ~self.done
        self.done |= first
        return first, ok

    def reset(self, idx):
        self.count[idx] = 0
        self.done[idx] = False


# ----------------------------------------------------------------------------- contacts


class ContactMonitor:
    """Contact forces between robot links and the fridge links, peak over the sampled steps.

    Pairs: (tool, door), (tool, body), (robot link k, door|body) for the arm links (tool excluded). Force =
    impulse / physics dt (PhysX contact impulses of the last physics step). On the GPU all pairs of all envs are
    one ``gpu_create_contact_pair_impulse_query``.
    """

    def __init__(self, env, tool_link: str, arm_links: list[str], door_link: str, body_link: str):
        self.env = env
        sc = env.scene
        robot = env.agent.robot
        twin = env.twin
        self.dt = float(sc.px.timestep)
        tool = robot.links_map[tool_link]
        door, body = twin.links_map[door_link], twin.links_map[body_link]
        self.groups = {"tool_door": [(tool, door)], "tool_body": [(tool, body)],
                       "arm_object": [(robot.links_map[n], o) for n in arm_links for o in (door, body)]}
        self.pairs = [p for g in self.groups.values() for p in g]
        self.gpu = env.gpu_sim_enabled
        self.B = env.num_envs
        self.query = None
        if self.gpu:
            body_pairs = [(a._bodies[b], c._bodies[b]) for a, c in self.pairs for b in range(self.B)]
            self.query = sc.px.gpu_create_contact_pair_impulse_query(body_pairs)
        self.reset_peaks()

    def reset_peaks(self):
        import torch

        dev = self.env.device
        self.peak = {k: torch.zeros(self.B, device=dev) for k in self.groups}
        self.last = {k: torch.zeros(self.B, 3, device=dev) for k in self.groups}
        self.n_samples = 0

    def _forces(self):
        """{group: [B] max |F| over the group's pairs}, {group: [B,3] force of its first pair}."""
        import torch

        if self.gpu:
            sc = self.env.scene
            sc.px.gpu_query_contact_pair_impulses(self.query)
            imp = self.query.cuda_impulses.torch().clone().reshape(len(self.pairs), self.B, 3) / self.dt
        else:
            from mani_skill.utils import sapien_utils

            contacts = self.env.scene.px.get_contacts()
            imp = torch.stack([torch.as_tensor(sapien_utils.get_pairwise_contact_impulse(
                contacts, a._bodies[0].entity, c._bodies[0].entity), dtype=torch.float32)[None]
                for a, c in self.pairs]).to(self.env.device) / self.dt
        out, first, k = {}, {}, 0
        for g, pairs in self.groups.items():
            f = imp[k:k + len(pairs)]
            out[g] = torch.linalg.norm(f, dim=-1).amax(0)
            first[g] = f[0]
            k += len(pairs)
        return out, first

    def accumulate(self):
        import torch

        mag, first = self._forces()
        for g in self.groups:
            self.peak[g] = torch.maximum(self.peak[g], mag[g])
            self.last[g] = first[g]
        self.n_samples += 1


# ----------------------------------------------------------------------------- env


def load_task_bundle(task_path):
    """(task dict, twin TwinConfig, derived dict)."""
    from ..config import load_config
    from ..rl.config import derived, load_task

    task = load_task(task_path)
    twin = load_config(task["twin_config"])
    s = task["sim"]
    if (twin.sim.sim_freq, twin.sim.control_freq) != (s["sim_freq"], s["control_freq"]):
        import dataclasses

        twin = dataclasses.replace(twin, sim=dataclasses.replace(twin.sim, sim_freq=s["sim_freq"],
                                                                  control_freq=s["control_freq"]))
    if twin.robot is None or twin.robot.uid != "doosan_m0609_pointed_tip":
        raise ValueError(f"{task['twin_config']}: the task needs robot doosan_m0609_pointed_tip")
    if twin.robot.control_mode != "pd_joint_pos":
        raise ValueError("the task twin config must use pd_joint_pos (the task env selects its own low-level mode: "
                         "pd_joint_pos, or pd_joint_pos_vel for control.mode tcp_velocity)")
    if not np.allclose(twin.T_world_root, np.eye(4)) or not np.allclose(twin.robot.T_world_base, np.eye(4)):
        raise ValueError("task assumes world = robot base_link = fridge static_link (identity root/base poses)")
    return task, twin, derived(task)


def policy_sensor_uid(view: int) -> str:
    """SAPIEN sensor uid of policy view ``view`` (0 = the primary camera, kept as ``policy_cam``)."""
    return "policy_cam" if view == 0 else f"policy_cam_{view}"


@functools.lru_cache(maxsize=1)
def task_env_class():
    import sapien
    import torch
    from mani_skill.sensors.camera import CameraConfig
    from mani_skill.utils.structs.types import SimConfig

    from ..sim.domain_randomization import apply_to_scene, asset_inertial
    from ..sim.env import _env_class, sapien_pose_from_c2w

    Base = _env_class()

    class CloseFridgeEnv(Base):
        """Twin env + task: per-scene physics, policy camera, mask-correct partial resets."""

        def __init__(self, *, task_config_path: str | None = None, bundle=None, physics_samples=None,
                     visual: bool = True, **kwargs):
            if bundle is None:
                bundle = load_task_bundle(task_config_path)
            self.task, twin, self.derived = bundle
            self._physics_samples = physics_samples
            self._visual = visual
            self.physics_records: list = []
            self.contacts = None
            self._asset_inertial = None
            from ..rendering.cropped_camera import CropSpec

            self.crops = CropSpec.views_from_task(self.task)
            self.crop = self.crops[0]
            self._crop_cams = []
            for cr in self.crops:
                cam = next(c for c in twin.cameras if c.name == cr.camera)
                cr.check_inside(cam.width, cam.height)
                self._crop_cams.append(cam)
            kwargs.setdefault("reward_mode", "none")
            super().__init__(twin_config=twin, sensor_cameras=visual, **kwargs)

        @property
        def _default_sim_config(self):
            s = self._twin_config.sim
            return SimConfig(sim_freq=s.sim_freq, control_freq=s.control_freq)

        @property
        def _default_sensor_configs(self):
            if not self._visual:
                return []
            return [CameraConfig(uid=policy_sensor_uid(i), pose=sapien_pose_from_c2w(c.T_world_camera), width=cr.W,
                                 height=cr.H, intrinsic=cr.K_crop(c.K), near=0.01, far=20.0, shader_pack="default")
                    for i, (cr, c) in enumerate(zip(self.crops, self._crop_cams))]

        def _load_scene(self, options):
            super()._load_scene(options)
            t = self.task
            if self._asset_inertial is None:
                self._asset_inertial = asset_inertial(self.twin, t["moving_link"])
            samples = self._physics_samples
            if samples is None:
                # gym.make / diagnostics: the sim URDF's identified nominal values for every env
                from ..rl.preflight import _urdf_joint_and_inertial
                from ..sim.domain_randomization import PhysicsSample

                u = _urdf_joint_and_inertial(self._twin_config.urdf, t["joint"], t["moving_link"])
                samples = [PhysicsSample(f"nominal-{i}", u["J_axis"], u["damping"], u["friction"], 1.0)
                           for i in range(self.num_envs)]
                self._physics_samples = samples
            if len(samples) != self.num_envs:
                raise ValueError(f"{len(samples)} physics samples for {self.num_envs} envs")
            self.physics_records = apply_to_scene(self.twin, t["joint"], t["moving_link"], samples,
                                                  self._asset_inertial)
            self.contacts = None  # handles are rebuilt after (re)configuration

        def set_physics_samples(self, samples) -> None:
            """Takes effect at the next reconfiguration (``reset(options={'reconfigure': True})``)."""
            self._physics_samples = list(samples)

        def _initialize_episode(self, env_idx, options):
            n = len(env_idx)
            dev = self.device
            dq = options.get("door_q") if options else None
            rq = options.get("robot_q") if options else None
            if dq is None or rq is None:
                # ManiSkill's own construction-time reset: nominal start (door at the open reference, config
                # robot pose); every task reset from the policy wrapper passes manifest starts explicitly
                dq = [self.task["q_open_reference"]] * n
                rq = np.repeat(np.asarray(self._twin_config.robot.initial_qpos, np.float64)[None], n, 0)
            dq = torch.as_tensor(dq, dtype=torch.float32, device=dev).reshape(n, 1)
            rq = torch.as_tensor(rq, dtype=torch.float32, device=dev).reshape(n, -1)
            r = self.agent.robot
            r.set_qpos(rq)
            r.set_qvel(torch.zeros_like(rq))
            r.set_joint_drive_targets(rq, joints=r.get_active_joints())
            if self.control_mode == "pd_joint_pos_vel":  # velocity mode: start at rest
                r.set_joint_drive_velocity_targets(torch.zeros_like(rq), joints=r.get_active_joints())
            self.twin.set_qpos(dq)
            self.twin.set_qvel(torch.zeros_like(dq))
            self.twin.set_joint_drive_targets(dq, joints=self.twin.get_active_joints())

        def _after_simulation_step(self):
            if self.contacts is not None and self.task["sim"]["contact_sampling"] == "physics":
                self.contacts.accumulate()

        def _after_control_step(self):
            if self.contacts is not None and self.task["sim"]["contact_sampling"] == "control":
                self.contacts.accumulate()

        def ensure_contacts(self):
            if self.contacts is None:
                arm = [f"link_{i}" for i in range(1, 7)] + ["base_link"]
                self.contacts = ContactMonitor(self, "tool_pointed_tip", arm, self.task["moving_link"],
                                               self.task["static_link"])
            return self.contacts

        def evaluate(self):
            return dict()

    return CloseFridgeEnv


def register_task(max_episode_steps: int | None = None) -> str:
    from mani_skill.utils.registration import REGISTERED_ENVS
    from mani_skill.utils.registration import register_env as _register

    if TASK_ID not in REGISTERED_ENVS:
        # 100 policy steps x 5 control steps (the policy wrapper applies the policy-level horizon itself)
        _register(TASK_ID, max_episode_steps=max_episode_steps or 500)(task_env_class())
    return TASK_ID


def sim_control_mode(task: dict) -> str:
    """ManiSkill low-level mode: absolute joint targets (delta-position task) or targets + velocity feed-forward."""
    from ..rl.config import control_mode

    return "pd_joint_pos_vel" if control_mode(task) == "tcp_velocity" else "pd_joint_pos"


def make_task_env(bundle, physics_samples, *, num_envs: int, sim_backend: str, visual: bool):
    cls = task_env_class()
    return cls(bundle=bundle, physics_samples=physics_samples, visual=visual, num_envs=num_envs,
               sim_backend=sim_backend, render_backend="gpu" if visual else "none", obs_mode="none",
               control_mode=sim_control_mode(bundle[0]))


# ----------------------------------------------------------------------------- reset manifest


def tcp_rotation(task) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(task["control"]["tcp_orientation_rotvec"]).as_matrix()


def build_reset_manifest(bundle, n: int, seed: int = 0, *, max_tries: int = 20, device: str = "cpu") -> dict:
    """Feasible starts: door q, robot q (IK, limits), TCP outside the door, contact-free in PhysX (CPU env).

    Candidates: e ~ U(open_fraction), TCP = pushing-patch centre + U(+-jitter) along width/height +
    U(standoff) outward, fixed tool orientation; IK warm-started from the config's (robot-branch checked)
    initial_qpos. A candidate is rejected (and resampled with the same RNG) if IK fails, a joint limit is hit,
    or the robot touches the fridge after one physics step at rest.
    """
    import torch

    from ..robots.doosan import build_urdf
    from ..robots.tcp_controller import BatchedKinematics
    from ..sim.domain_randomization import PhysicsSample

    task, twin, _ = bundle
    geo = DoorGeometry.from_task(task, twin.urdf)
    kin = BatchedKinematics(build_urdf("pointed_tip"), device=device)
    rng = np.random.default_rng(seed)
    R = torch.as_tensor(tcp_rotation(task), dtype=torch.float64)[None]
    seed_q = torch.as_tensor(np.asarray(twin.robot.initial_qpos, np.float64))[None]
    rs = task["reset"]
    J0 = 1.0
    env = make_task_env(bundle, [PhysicsSample("manifest", J0, 0.0, 0.0, 1.0)], num_envs=1,
                        sim_backend="physx_cpu", visual=False)
    # physics values are irrelevant for the static contact check; the sample above only satisfies the API
    out = {"door_q": [], "robot_q": [], "tcp": [], "open_fraction": [], "standoff": []}
    rejected = {"ik": 0, "contact": 0}
    try:
        env.reset(seed=0, options={"door_q": [task["q_open_reference"]], "robot_q": seed_q.numpy()})
        robot_ents = {l._bodies[0].entity for l in env.agent.robot.links}
        twin_ents = {l._bodies[0].entity for l in env.twin.links}
        while len(out["door_q"]) < n:
            ok = False
            for _ in range(max_tries):
                f = rng.uniform(*rs["open_fraction"])
                q = task["q_closed"] + f * (task["q_open_reference"] - task["q_closed"])
                du, dv = rng.uniform(-rs["tangent_jitter_m"], rs["tangent_jitter_m"], 2)
                d = rng.uniform(*rs["standoff_m"])
                qt = torch.tensor([q], dtype=torch.float64)
                p = geo.patch_point(qt, torch.tensor([du], dtype=torch.float64), dv, d)
                qr, pe, re, good = kin.ik(p, R, seed_q, iters=200)
                if not bool(good[0]):
                    rejected["ik"] += 1
                    continue
                env.reset(options={"door_q": [q], "robot_q": qr.numpy()})
                env.scene.px.step()
                touch = any(
                    any(pt.separation < 1e-3 for pt in c.points)
                    for c in env.scene.px.get_contacts()
                    if ({c.bodies[0].entity, c.bodies[1].entity} & robot_ents)
                    and ({c.bodies[0].entity, c.bodies[1].entity} & twin_ents))
                if touch:
                    rejected["contact"] += 1
                    continue
                out["door_q"].append(q)
                out["robot_q"].append(qr[0].numpy())
                out["tcp"].append(p[0].numpy())
                out["open_fraction"].append(f)
                out["standoff"].append(d)
                ok = True
                break
            if not ok:
                raise RuntimeError(f"reset manifest: no feasible start in {max_tries} tries (rejected {rejected})")
    finally:
        env.close()
    res = {k: np.asarray(v) for k, v in out.items()}
    res["rejected_ik"] = np.array(rejected["ik"])
    res["rejected_contact"] = np.array(rejected["contact"])
    return res


def manifest_path(task: dict, cache_dir: str | Path, seed: int = 0) -> Path:
    from ..rl.config import digest

    # velocity-mode keys do not change the starts: same manifest for both control modes
    ctrl = {k: v for k, v in task["control"].items() if k not in ("mode", "max_speed_m_s", "max_acc_m_s2",
                                                                    "orientation_gain")}
    key = digest({"reset": task["reset"], "push_region": task["push_region"], "control": ctrl,
                  "twin": task["twin_config"], "q": [task["q_closed"], task["q_open_reference"]], "seed": seed,
                  "version": 1})[:16]
    return Path(cache_dir) / f"reset_manifest_{key}.npz"


def _manifest_worker(task_path: str, out: str, seed: int) -> None:
    b = load_task_bundle(task_path)
    m = build_reset_manifest(b, b[0]["reset"]["manifest_size"], seed)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out).with_suffix(".tmp.npz")
    np.savez(tmp, **m)
    tmp.rename(out)


def load_or_build_manifest(task_path: str, cache_dir: str | Path, seed: int = 0) -> tuple[dict, Path]:
    """Cached manifest; built in a spawned process (its CPU PhysX contact check would otherwise prevent
    enabling GPU PhysX in this process)."""
    import multiprocessing as mp

    from ..rl.config import load_task

    p = manifest_path(load_task(task_path), cache_dir, seed)
    if not p.is_file():
        proc = mp.get_context("spawn").Process(target=_manifest_worker, args=(str(task_path), str(p), seed))
        proc.start()
        proc.join()
        if proc.exitcode != 0 or not p.is_file():
            raise RuntimeError(f"reset manifest build failed (exit {proc.exitcode})")
    return dict(np.load(p)), p


# ----------------------------------------------------------------------------- scripted validation policy


def scripted_action(geo: DoorGeometry, tcp_p, door_q, max_step: float, *, depth: float = 0.015,
                    q_tol: float = 0.035, approach_standoff: float = 0.01, rest_when_closed: bool = False):
    """Privileged scripted pusher (validation only, never a training signal or demonstration).

    Approach: TCP to a point ``approach_standoff`` outside the pushing-patch centre; then push towards a point
    ``depth`` behind the face (the door moves away, the target moves with it); once |q - q_closed| < q_tol,
    retract along the face normal (``rest_when_closed``: stop instead, for the rest-to-rest velocity task). With
    velocity control ``max_step`` is the distance per policy step at full speed. Returns actions [B,3] in [-1, 1].
    """
    import torch

    u, v, w = geo.face_coords(tcp_p, door_q)
    centre_u = 0.5 * (geo.u_range[0] + geo.u_range[1])
    centre_v = 0.5 * (geo.v_range[0] + geo.v_range[1])
    lateral = torch.sqrt((u - centre_u) ** 2 + (v - centre_v) ** 2)
    pushing = (lateral < 0.03) & (w < 0.03)
    sd = torch.where(pushing, torch.full_like(w, -depth), torch.full_like(w, approach_standoff))
    target = geo.patch_point(door_q, 0.0, 0.0, sd)
    a = (target - tcp_p) / max_step
    closed = (door_q - geo.q_closed).abs() < q_tol
    a = torch.where(closed[:, None], torch.zeros_like(a) if rest_when_closed else geo.normal_world(door_q), a)
    return a.clamp(-1.0, 1.0).float()
