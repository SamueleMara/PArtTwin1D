"""Per-link 3D Gaussians inside ManiSkill's own SAPIEN viewer (``env.render_human()``).

How it works (one thread, one frame, one camera):

1. The env is created with SAPIEN rendering enabled and a viewer ``CameraConfig``
   whose shader pack is the generated compositing pack
   (:mod:`parttwin1d.viewer.sapien_shader`). ManiSkill's ``render_human()`` builds
   the standard ``sapien.utils.Viewer`` from it — the normal ManiSkill GUI.
2. :class:`GaussianLayerPlugin` (a SAPIEN viewer plugin) runs in
   ``before_render`` every frame — after the viewer has applied mouse input
   (ControlWindow.after_render of the previous frame) and synced PhysX poses
   (``window.update_render``). It reads the window camera (model + projection
   matrix), renders the Gaussians with gsplat from exactly that camera and the
   current PhysX link poses, and uploads premultiplied RGBA + optical-Z depth as
   the textures ``GaussianColor`` / ``GaussianDepth``.
3. SAPIEN rasterizes its scene (collision proxies, joint axes, frames) and the
   patched composite pass depth-composites the Gaussian layer into the same frame.

Result: the splats are locked to the SAPIEN camera with zero frame lag; there is
no network transport. Window camera conventions (verified, sub-pixel):
``T_world_camera(OpenCV) = M_model(OpenGL c2w) @ diag(1,-1,-1,1)``,
``fx = W/2·P00, fy = -H/2·P11, cx = W/2·(1-P02), cy = H/2·(1-P12)``.

Scope: ``physx_cpu`` only — the SAPIEN viewer's built-in ArticulationWindow and
the per-frame pose sync write/read CPU PhysX objects. (The web GUI supports both.)
"""
from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

import numpy as np

from ..geometry.cameras import look_at_c2w, vertical_fov_from_K
from ..rendering.cameras import RenderCamera
from ..rendering.observations import export_result, rgb_uint8

EMPTY_DEPTH = 1.0e9
GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def window_render_camera(window, scale: float = 1.0) -> RenderCamera:
    """OpenCV RenderCamera equivalent to the SAPIEN viewer window camera."""
    try:
        W, H = (int(v) for v in window.get_picture_size("Color"))
    except IndexError:  # render targets do not exist before the first frame
        W, H = (int(v) for v in window.size)
    P = np.asarray(window.get_camera_projection_matrix(), np.float64)
    M = np.asarray(window.get_camera_model_matrix(), np.float64)
    K = np.array([[W / 2 * P[0, 0], 0.0, W / 2 * (1 - P[0, 2])],
                  [0.0, -H / 2 * P[1, 1], H / 2 * (1 - P[1, 2])],
                  [0.0, 0.0, 1.0]])
    cam = RenderCamera("sapien_viewer", W, H, K, M @ GL_TO_CV, "virtual")
    if scale != 1.0:
        cam = cam.resized(max(16, round(W * scale)), max(16, round(H * scale)))
    return cam


class OrbitController:
    """Standard free-orbit camera (z-up): pivot, yaw, pitch, distance.

    left-drag: orbit around the pivot · right/middle-drag (or shift+left): pan the
    pivot in the image plane (scaled so the point under the cursor follows it) ·
    wheel: zoom (multiplicative). No roll.
    """

    ORBIT_RAD_PER_PX = 0.006

    def __init__(self):
        self.center = np.zeros(3)
        self.yaw = 0.0
        self.pitch = 0.3
        self.dist = 1.0

    def set_from(self, eye, center):
        eye, center = np.asarray(eye, float), np.asarray(center, float)
        d = center - eye
        self.dist = max(float(np.linalg.norm(d)), 1e-6)
        d /= self.dist
        self.center = center
        self.yaw = float(np.arctan2(d[1], d[0]))
        self.pitch = float(np.arcsin(np.clip(-d[2], -1, 1)))  # >0: looking down

    @property
    def forward(self):
        cp = np.cos(self.pitch)
        return np.array([cp * np.cos(self.yaw), cp * np.sin(self.yaw), -np.sin(self.pitch)])

    @property
    def eye(self):
        return self.center - self.dist * self.forward

    def c2w(self):
        return look_at_c2w(self.eye, self.center, up=(0.0, 0.0, 1.0))

    def orbit(self, dx, dy):
        self.yaw -= self.ORBIT_RAD_PER_PX * dx
        self.pitch = float(np.clip(self.pitch + self.ORBIT_RAD_PER_PX * dy, -1.55, 1.55))

    def pan(self, dx, dy, height_px, fovy):
        T = self.c2w()
        m_per_px = 2.0 * self.dist * np.tan(fovy / 2.0) / max(height_px, 1)
        # drag right -> scene follows the cursor -> pivot moves left (camera -X)
        self.center = self.center + (-dx * T[:3, 0] - dy * T[:3, 1]) * m_per_px

    def zoom(self, notches, min_dist=1e-3, max_dist=1e3):
        self.dist = float(np.clip(self.dist * 0.85 ** notches, min_dist, max_dist))


from ..sim.env import sapien_pose_from_c2w  # noqa: E402  (single implementation)


def _make_plugin_class():
    from sapien.utils.viewer.plugin import Plugin

    class GaussianLayerPlugin(Plugin):
        def __init__(self, app):
            self.app = app
            self._key = None
            self._size = None
            self._tex = None
            self.frames = 0
            self.last_ms = {"gsplat": 0.0, "upload": 0.0}

        # ---------------------------------------------------------- textures
        def _ensure_textures(self, w, h):
            import sapien

            if self._size == (w, h):
                return
            col = sapien.render.RenderTexture2D(np.zeros((h, w, 4), np.uint8), "r8g8b8a8unorm",
                                                filter_mode="linear", address_mode="edge")
            dep = sapien.render.RenderTexture2D(np.full((h, w, 1), EMPTY_DEPTH, np.float32), "r32sfloat",
                                                filter_mode="nearest", address_mode="edge")
            self.viewer.window.set_camera_texture("GaussianColor", col)
            self.viewer.window.set_camera_texture("GaussianDepth", dep)
            self._tex, self._size = (col, dep), (w, h)

        def init(self, viewer):
            super().init(viewer)
            self._ensure_textures(1, 1)

        def clear(self):
            self._size = None
            self._ensure_textures(1, 1)
            self._key = None

        # ---------------------------------------------------------- per frame
        def before_render(self):
            app = self.app
            try:
                if app._first_frame_done:
                    app.handle_camera_input()
                app.enforce_proxy_visibility()
                if not app.show_gaussians:
                    if self._size != (1, 1):
                        self.clear()
                    return
                snap = app.current_snapshot()
                cam = window_render_camera(self.viewer.window, app.render_scale)
                key = (snap.revision, cam.width, cam.height, cam.K.tobytes(), cam.T_world_camera.tobytes(),
                       app.sh_degree, app.show_background)
                if key == self._key:
                    return  # nothing changed: keep the uploaded layer
                import torch

                t0 = time.perf_counter()
                r = app.renderer
                r.update_from_snapshot(snap)
                res = r.render(cam, background=(0.0, 0.0, 0.0), sh_degree=app.sh_degree)  # premultiplied
                rgba = torch.cat([res.rgb, res.alpha[..., None]], -1)
                rgba8 = (rgba.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
                depth = torch.nan_to_num(res.depth, nan=EMPTY_DEPTH)[..., None].cpu().numpy()
                t1 = time.perf_counter()
                self._ensure_textures(cam.width, cam.height)
                self._tex[0].upload(rgba8)
                self._tex[1].upload(depth)
                t2 = time.perf_counter()
                self.last_ms = {"gsplat": (t1 - t0) * 1e3, "upload": (t2 - t1) * 1e3}
                self.last_camera = cam
                self.last_result = res
                self._key = key
                self.frames += 1
            except Exception as exc:  # never kill the viewer loop
                app.report_error("gaussian layer", exc)

        def get_ui_windows(self):
            try:
                return self.app.build_panel()
            except Exception as exc:
                self.app.report_error("panel", exc)
                return []

    return GaussianLayerPlugin


class ManiSkillGaussianViewer:
    """ManiSkill ``render_human`` viewer with the Gaussian layer and a twin panel."""

    def __init__(self, cfg, *, width: int = 1280, height: int = 800, render_scale: float = 1.0,
                 collision_proxies: bool = True, out_dir="outputs", device: str = "cuda", sim_backend: str = "physx_cpu"):
        from ..rendering.gsplat_backend import ArticulatedGaussianRenderer
        from ..sim.articulation import ArticulationDriver
        from ..sim.env import create_env
        from .sapien_shader import build_shader_pack

        if sim_backend != "physx_cpu":
            raise ValueError("the ManiSkill/SAPIEN viewer mode supports sim_backend='physx_cpu' only "
                             "(use `parttwin gui` for physx_cuda)")
        self.cfg = cfg
        self.out_dir = Path(out_dir).resolve() / time.strftime(f"maniskill_gui_{cfg.object_name}_%Y%m%d_%H%M%S")
        self.shader_pack = build_shader_pack()
        self.renderer = ArticulatedGaussianRenderer.from_config(cfg, device=device)
        # initial viewer camera: same framing as the web GUI
        self.env = create_env(cfg, sim_backend, render_backend="gpu", render_mode="human",
                              collision_proxies=collision_proxies,
                              viewer_options={"shader_pack": self.shader_pack, "width": width, "height": height,
                                              "fov": 0.9})
        self.env.reset(seed=0)
        self.driver = ArticulationDriver(self.env, cfg)
        self.renderer.bind_articulation(self.env.twin)
        self._snap = self.driver.snapshot("reset")
        self._snap_sig = None
        self.renderer.update_from_snapshot(self._snap)

        # UI state (bound to ImGui widgets)
        self.show_gaussians = True
        self._show_proxies = False
        self.collision_proxies = collision_proxies
        self.render_scale = float(render_scale)
        self.sh_degree = self.renderer.sh_degree
        self.mode_index = 0  # 0 kinematic, 1 dynamics
        self.run_physics = False
        self.playing = False
        self.play_speed = 1.0
        self._phase = 0.0
        self.force_value = 0.0
        self.camera_index = 0
        self.status_lines: list[str] = []
        self.errors: list[str] = []
        self._last_t = time.perf_counter()
        self._fps = 0.0

        # With render_mode="human", ManiSkill's BaseEnv._reconfigure has ALREADY
        # created its viewer (sapien_env.py: create_viewer + _setup_viewer) but not
        # drawn it yet. Use that window — creating another one leaves a second,
        # never-polled window that freezes ("not responding") and steals input.
        from mani_skill.utils import sapien_utils

        if self.env._viewer is None:  # only if ManiSkill did not create one
            self.env._viewer = sapien_utils.create_viewer(self.env._viewer_camera_config)
            self.env._setup_viewer()
        self.viewer = self.env._viewer
        self.plugin = _make_plugin_class()(self)
        self.plugin.init(self.viewer)
        self.viewer.plugins.append(self.plugin)
        self._install_camera_controls()
        _, self._obj_r = self.object_center_radius()
        self._set_proxy_visibility(False)
        self.root_entity = self.env.twin.links_map[self.driver.urdf.root_links[0]]._objs[0].entity
        self._first_frame_done = False

    # ---------------------------------------------------------------- helpers
    @property
    def window(self):
        return self.viewer.window

    def report_error(self, source, exc):
        msg = f"{source}: {type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else f"{source}: {exc}"
        print(f"[parttwin maniskill-gui] ERROR {msg}", flush=True)
        if isinstance(exc, BaseException):
            traceback.print_exc()
        self.errors = ([msg] + self.errors)[:4]

    def object_center_radius(self, include_robot: bool = False):
        m = self.renderer.world_means(include_static=False)
        lo = m.min(0).values.cpu().numpy().astype(np.float64)
        hi = m.max(0).values.cpu().numpy().astype(np.float64)
        rob = getattr(self, "driver", None) and self.driver.robot
        if include_robot and rob:
            from ..geometry.se3 import world_from_maniskill_pose

            pts = np.array([world_from_maniskill_pose(lk.pose)[:3, 3] for lk in rob.robot.get_links()])
            lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
        return (lo + hi) / 2, float(np.linalg.norm(hi - lo) / 2) or 0.5

    # ------------------------------------------------------------- camera control
    # SAPIEN's ControlWindow rotates on RIGHT-drag, picks entities on left-click,
    # re-centres its orbit on the selected link origin every frame and leaves orbit
    # mode on pan. Its camera handlers are disabled (see _install_camera_controls)
    # and replaced by OrbitController: left orbit, right/middle pan, wheel zoom.
    def _install_camera_controls(self):
        from sapien.utils.viewer.control_window import ControlWindow

        cw = next(p for p in self.viewer.plugins if isinstance(p, ControlWindow))
        for name in ("_handle_input_mouse", "_handle_input_wasd", "_handle_input_f", "_handle_input_esc",
                     "_handle_click", "_handle_focused_entity"):
            setattr(cw, name, lambda *a, **k: None)
        self.orbit = OrbitController()
        self._override_pose = None  # exact calibrated pose until the user moves the camera

    def _apply_camera(self):
        if self._override_pose is not None:
            self.viewer.set_camera_pose(self._override_pose)
        else:
            self.viewer.set_camera_pose(sapien_pose_from_c2w(self.orbit.c2w()))

    def handle_camera_input(self):
        """Called every frame (before the Gaussian layer reads the camera)."""
        w = self.window
        dx, dy = (float(v) for v in w.mouse_delta)
        wheel = w.mouse_wheel_delta
        notches = float(wheel[0]) or float(wheel[1])
        left, right, middle = w.mouse_down(0), w.mouse_down(1), w.mouse_down(2)
        moved = False
        if (dx or dy) and (left or right or middle):
            if self._override_pose is not None:  # leave the calibrated pose, keep its view
                self._adopt_override()
            if left and not w.shift:
                self.orbit.orbit(dx, dy)
            else:
                H = int(w.size[1])
                self.orbit.pan(dx, dy, H, float(w.fovy))
            moved = True
        if notches:
            if self._override_pose is not None:
                self._adopt_override()
            self.orbit.zoom(notches, min_dist=0.02 * self._obj_r, max_dist=100 * self._obj_r)
            moved = True
        if w.key_press("f"):
            self._frame_object()
            moved = False
        if moved:
            self._apply_camera()

    def _adopt_override(self):
        from ..geometry.se3 import matrix_from_pose

        T = matrix_from_pose(self._override_pose.p, self._override_pose.q)
        eye, fwd = T[:3, 3], T[:3, 0]  # SAPIEN camera: x forward
        c, _ = self.object_center_radius()
        dist = max(float(np.dot(c - eye, fwd)), 0.05)
        self.orbit.set_from(eye, eye + fwd * dist)
        self._override_pose = None

    def orbit_view(self, eye, center):
        self._override_pose = None
        self.orbit.set_from(eye, center)
        self._apply_camera()

    def _frame_object(self):
        c, r = self.object_center_radius(include_robot=True)  # frame object + robot
        self._obj_r = r
        d = np.array([1.0, -1.4, 0.9]) / np.linalg.norm([1.0, -1.4, 0.9])
        self.window.set_camera_parameters(0.01, 100.0, 0.9)
        self.orbit_view(c + d * 3.2 * r, c)

    def _set_proxy_visibility(self, visible: bool):
        self._show_proxies = bool(visible)
        self.enforce_proxy_visibility()

    def enforce_proxy_visibility(self):
        """Called every frame: SAPIEN's Viewer.select_entity() overrides the selected
        entity's visibility (highlight 0.5, previous one reset to 1), which would
        re-show hidden proxies and occlude the splats inside them."""
        import sapien

        if not self.collision_proxies:
            return
        want = 1.0 if self._show_proxies else 0.0
        for link in self.env.twin.links:
            for obj in link._objs:
                rb = obj.entity.find_component_by_type(sapien.render.RenderBodyComponent)
                if rb is not None and rb.visibility != want:
                    rb.visibility = want

    @property
    def show_proxies(self):
        return self._show_proxies

    @show_proxies.setter
    def show_proxies(self, v):
        self._set_proxy_visibility(bool(v))

    @property
    def show_background(self) -> bool:
        from ..config.schema import BACKGROUND_LINK

        return self.renderer.has_background and self.renderer.link_visible(BACKGROUND_LINK)

    @show_background.setter
    def show_background(self, v):
        from ..config.schema import BACKGROUND_LINK

        if self.renderer.has_background:
            self.renderer.set_link_visible(BACKGROUND_LINK, bool(v))

    def current_snapshot(self):
        """Fresh snapshot when q / link poses changed (also via SAPIEN's own joint sliders)."""
        art = self.env.twin
        q = art.get_qpos()[0].numpy().copy()
        sig = q.tobytes() + b"".join(art.links_map[n].pose.raw_pose[0].numpy().tobytes()
                                     for n in self.driver.bound_links)
        if sig != self._snap_sig:
            mode = "dynamics" if self.mode_index == 1 else "kinematic"
            self._snap = self.driver.snapshot(mode)
            self._snap_sig = sig
        return self._snap

    # ---------------------------------------------------------------- mode
    @property
    def mode_index(self) -> int:
        return getattr(self, "_mode_index", 0)

    @mode_index.setter
    def mode_index(self, v) -> None:
        """0 kinematic, 1 dynamics. Entering either resets inputs; dynamics starts
        as FREE motion with no external force (no hidden PD hold)."""
        v = int(v)
        if v == getattr(self, "_mode_index", None):
            return
        self._mode_index = v
        self.playing = False
        self._drive_target = {}
        self.force_value = 0.0
        if getattr(self, "driver", None) is not None:
            self.driver.set_drive_mode("free")
            if self.driver.robot is not None:  # robot holds its current pose under PD
                self.driver.robot.set_target(self.driver.robot.get_q())
        self.status_lines = ["dynamics: free joint, no external force" if v else "kinematic preview"]

    # ---------------------------------------------------------------- actions
    def set_joint(self, name, value):
        try:
            if self.mode_index == 1:
                self.force_value = 0.0  # a PD target replaces a force input
                self._drive_target = {**getattr(self, "_drive_target", {}), name: float(value)}
            else:
                self.playing = False
                self.driver.set_joint_kinematic(name, float(value))
        except Exception as exc:
            self.report_error("joint", exc)

    def set_robot_joint(self, name, value):
        try:
            r = self.driver.robot
            if self.mode_index == 1:
                r.set_joint_target(name, float(value))
            else:
                q = r.get_q()
                q[r.joint_index[name]] = float(value)
                r.set_q_kinematic(q)
        except Exception as exc:
            self.report_error("robot", exc)

    def robot_initial_pose(self):
        r = self.driver.robot
        if self.mode_index == 1:
            r.set_target(r.q0)
        else:
            r.set_q_kinematic(r.q0)

    def reset(self):
        self.playing = False
        self.run_physics = False
        self._drive_target = {}
        self.driver.reset_to_q0()

    def snap_to_camera(self):
        if not self.cfg.cameras:
            return
        spec = self.cfg.cameras[self.camera_index % len(self.cfg.cameras)]
        self.window.set_camera_parameters(0.01, 100.0, vertical_fov_from_K(spec.K, spec.height))
        self._override_pose = sapien_pose_from_c2w(spec.T_world_camera)  # exact pose (incl. roll)
        self._apply_camera()

    def free_camera(self):
        self._frame_object()

    def export(self):
        out = self.out_dir / time.strftime("snapshot_%H%M%S")
        out.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        pic = np.asarray(self.window.get_picture("Color"))[..., :3]
        Image.fromarray(rgb_uint8(pic)).save(out / "viewer_composited.png")
        snap = self.current_snapshot()
        self.renderer.update_from_snapshot(snap)
        cam = window_render_camera(self.window)
        export_result(self.renderer.render(cam, segmentation=True), out, "viewer_gaussians",
                      {"camera_kind": "SAPIEN viewer camera (FOV-based pinhole)"})
        for spec in self.cfg.cameras:
            res = self.renderer.render(RenderCamera.from_spec(spec), segmentation=True)
            meta = {"camera_kind": "calibrated exact K"}
            if self.env.unwrapped.agent is not None:
                from ..rendering.robot_layer import composite_robot, robot_layer

                try:  # robot meshes from SAPIEN (same camera as a ManiSkill sensor), depth-tested with the Gaussians
                    res = composite_robot(res, robot_layer(self.env, spec.name))
                    meta["robot"] = "SAPIEN sensor camera, depth-composited"
                except Exception as exc:
                    self.report_error(f"robot layer {spec.name}", exc)
                    meta["robot"] = f"missing: {type(exc).__name__}: {exc}"
            export_result(res, out, spec.name, meta)
        (out / "state.json").write_text(json.dumps({"snapshot": snap.to_json()}, indent=2))
        self.status_lines = [f"saved {out}"]
        return out

    # ---------------------------------------------------------------- loop
    def step(self):
        now = time.perf_counter()
        dt = now - self._last_t
        self._last_t = now
        self._fps = 0.9 * self._fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)
        try:
            if self.run_physics and self.mode_index == 0:
                self.mode_index = 1  # "Run physics" implies dynamics mode
            if self.playing and self.mode_index == 0:
                j = next(j for j in self.driver.joints if j.bounded)
                self._phase = (self._phase + dt * self.play_speed / 4.0) % 1.0
                tri = 2 * self._phase if self._phase < 0.5 else 2 * (1 - self._phase)
                self.driver.set_joint_kinematic(j.name, j.lower + (j.upper - j.lower) * tri)
            if self.run_physics and self.mode_index == 1:
                n = max(1, round(dt / self.env.control_timestep)) if dt < 0.25 else 1
                tgt = getattr(self, "_drive_target", {})
                if self.force_value:
                    f = np.zeros(self.driver.dof)
                    f[0] = self.force_value
                    self.driver.step_dynamics(n, joint_force=f)
                elif tgt:
                    q = self.driver.get_q()
                    for name, v in tgt.items():
                        q[self.driver.joint_index[name]] = v
                    self.driver.step_dynamics(n, drive_target=q)
                    if self.driver.last_clamp_note:
                        self.status_lines = [self.driver.last_clamp_note]
                else:
                    self.driver.step_dynamics(n)  # free passive motion
        except Exception as exc:
            self.playing = self.run_physics = False
            self.report_error("update", exc)

    def frame(self):
        """One viewer frame: app updates, ManiSkill render_human, one-time setup."""
        self.step()
        self.env.render_human()
        if not self._first_frame_done:
            # SAPIEN plugins build their UI lazily on the first frame; afterwards
            # select the twin (SAPIEN Articulation window shows its joints) and
            # put the camera in orbit mode around the object.
            self._first_frame_done = True
            try:
                self.viewer.select_entity(self.root_entity)
                self._frame_object()
            except Exception as exc:
                self.report_error("initial view", exc)

    def run(self, max_frames: int | None = None, screenshot: str | None = None):
        n = 0
        try:
            while not self.viewer.closed:
                self.frame()
                n += 1
                if max_frames is not None and n >= max_frames:
                    if screenshot:
                        from PIL import Image

                        pic = np.asarray(self.window.get_picture("Color"))[..., :3]
                        Path(screenshot).parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(rgb_uint8(pic)).save(screenshot)
                    break
        finally:
            self.close()

    def close(self):
        try:
            if not self.viewer.closed:
                self.viewer.close()
        except Exception:
            pass
        self.env.close()

    # ---------------------------------------------------------------- ImGui panel
    def build_panel(self):
        import sapien.internal_renderer as R

        snap = self._snap
        ms = self.plugin.last_ms
        cam = getattr(self.plugin, "last_camera", None)
        info = [
            f"{self.cfg.object_name}: {self.renderer.gaussian_count} Gaussians (gsplat 1.5.3, SH {self.sh_degree})",
            f"viewer {self._fps:5.1f} fps | gsplat {ms['gsplat']:.1f} ms + upload {ms['upload']:.1f} ms"
            + (f" @ {cam.width}x{cam.height}" if cam is not None else ""),
            f"mode {'dynamics' if self.mode_index else 'kinematic'} | sim t {snap.sim_time:.2f} s | rev {snap.revision}",
            "Mouse: left-drag orbit | right/middle-drag pan | wheel zoom | F reset view",
            # exactly ONE status line: a fixed layout keeps sliders from jumping under
            # the cursor when messages or errors appear
            (f"ERROR {self.errors[0]}" if self.errors else (self.status_lines[0] if self.status_lines else "ready"))[:95],
        ]
        # Right edge, below the title bar, so the viewport centre stays free for the mouse.
        # ImGui persists window positions in ~/.sapien/imgui.ini by window ID; keying
        # the ID by window size keeps a position saved for another size from putting
        # the panel off-screen or over the viewport (user moves are still remembered).
        W, H = (int(v) for v in self.window.size)
        rob = self.driver.robot
        n_rob = (sum(j.commanded for j in rob.joints) + 2) if rob is not None else 0
        win = R.UIWindow().Label(f"PArtTwin1D twin##{W}x{H}").Pos(max(10, W - 430), 30).Size(420, 480 + 26 * n_rob)
        for line in info:
            win.append(R.UIDisplayText().Text(line))
        win.append(
            R.UICheckbox().Label("Show Gaussians (gsplat layer)").Bind(self, "show_gaussians"),
            R.UICheckbox().Label("Show collision proxies (occlude splats)").Bind(self, "show_proxies"),
        )
        if self.renderer.has_background:
            win.append(R.UICheckbox().Label("Show background (static room splats)").Bind(self, "show_background"))
        win.append(
            R.UISliderFloat().Label("Gaussian render scale").Min(0.25).Max(1.0).Bind(self, "render_scale"),
            R.UIInputInt().Label("SH degree").Bind(self, "sh_degree"),
        )
        joints = R.UISection().Label("Joints (kinematic: set q | dynamics: PD target)").Expanded(True)
        for j in self.driver.joints:
            lo, hi = (j.lower, j.upper) if j.bounded else (-np.pi, np.pi)
            q = float(snap.q[j.index])
            joints.append(
                R.UISliderFloat().Label(f"{j.name} [{j.unit}]").Id(f"pt_joint_{j.index}").Min(lo).Max(hi).Value(q)
                .Callback((lambda name: lambda p: self.set_joint(name, p.value))(j.name)))
        joints.append(R.UIButton().Label("Reset to q0").Callback(lambda _: self.reset()))
        win.append(joints)
        if rob is not None:
            rs = R.UISection().Label(f"Robot ({rob.uid}): kinematic teleport | dynamics PD target").Expanded(True)
            snap_q = snap.robot_target if self.mode_index == 1 else snap.robot_q
            for j in rob.joints:
                if not j.commanded:
                    continue
                rs.append(
                    R.UISliderFloat().Label(f"{j.name.replace('panda_', '')} [{j.unit}]").Id(f"pt_robot_{j.index}")
                    .Min(j.lower).Max(j.upper).Value(float(snap_q[j.index]))
                    .Callback((lambda name: lambda p: self.set_robot_joint(name, p.value))(j.name)))
            rs.append(R.UIButton().Label("Robot initial pose").Callback(lambda _: self.robot_initial_pose()))
            win.append(rs)
        pb = R.UISection().Label("Kinematic sweep / physics").Expanded(False)
        pb.append(
            R.UICheckbox().Label("Play sweep (kinematic)").Bind(self, "playing"),
            R.UISliderFloat().Label("Speed").Min(0.1).Max(4.0).Bind(self, "play_speed"),
            R.UIOptions().Style("select").Label("Mode").Items(["kinematic", "dynamics"]).BindIndex(self, "mode_index"),
            R.UICheckbox().Label("Run physics (dynamics)").Bind(self, "run_physics"),
            R.UISliderFloat().Label("Joint 0 force/torque [N·m|N] (free joint)").Min(-5.0).Max(5.0)
            .Bind(self, "force_value"),
        )
        win.append(pb)
        cams = R.UISection().Label("Cameras / export").Expanded(False)
        if self.cfg.cameras:
            cams.append(
                R.UIOptions().Style("select").Label("Calibrated").Items([c.name for c in self.cfg.cameras])
                .BindIndex(self, "camera_index"),
                R.UIButton().Label("Go to calibrated pose (pose + vertical FOV)").Callback(lambda _: self.snap_to_camera()),
            )
        cams.append(R.UIButton().Label("Reset view (F)").Callback(lambda _: self.free_camera()),
                    R.UIButton().Label("Export snapshot").Callback(lambda _: self.export()))
        win.append(cams)
        return [win]
