"""Thread-safe kinematic state for the web splat viewer (``parttwin web``).

The web viewer only *looks at* the articulated splats, so this coordinator is
kinematic: joint values are set through ManiSkill/SAPIEN (real PhysX link poses,
no home-made FK) and no time is simulated. Physics, robots and training live in
the default ManiSkill GUI (``parttwin gui``, ``viewer.maniskill_viewer``).

One thread owns the articulation:

1. GUI events call ``submit_*``; each gets a monotonically increasing request id.
   Joint targets are coalesced (latest value per joint wins); discrete commands
   use a bounded queue — rapid slider drags cannot build an unbounded backlog.
2. The owner thread applies pending work, captures an immutable
   :class:`StateSnapshot` and publishes it (atomic reference swap).
3. Subscribers (re-render, overlays, GUI readouts) run in the owner thread;
   renderers only read ``snapshot()``.

Idle without playback: the thread blocks on a condition variable (no busy loop).
Errors are logged and pushed to error subscribers, never silently swallowed.
Manual joint input pauses a running sweep.
"""
from __future__ import annotations

import collections
import threading
import time
import traceback
from dataclasses import dataclass


class CommandQueueFull(RuntimeError):
    pass


@dataclass
class PlaybackState:
    playing: bool = False
    loop: bool = True
    speed: float = 1.0
    period_s: float = 4.0       # full open->close cycle at speed 1
    joint: str | None = None
    phase: float = 0.0          # [0,1): triangle wave lower->upper->lower


@dataclass(frozen=True)
class ErrorEvent:
    time: float
    source: str
    message: str
    detail: str = ""


class SimulationCoordinator:
    MAX_COMMANDS = 128
    mode = "kinematic"

    def __init__(self, driver_factory, *, playback_hz: float = 30.0, history: int = 20000):
        self._factory = driver_factory
        self.tick_s = 1.0 / float(playback_hz)
        self._cond = threading.Condition()
        self._commands: collections.deque = collections.deque()
        self._joint_targets: dict = {}
        self._req = 0
        self._applied_req = -1
        self._stop = False
        self._snapshot = None
        self._subs: list = []
        self._err_subs: list = []
        self.errors: collections.deque = collections.deque(maxlen=100)
        self.history: collections.deque = collections.deque(maxlen=history)
        self.playback = PlaybackState()
        self.driver = None
        self.ready = threading.Event()
        self.failed: ErrorEvent | None = None
        self.publish_count = 0
        self._thread = threading.Thread(target=self._run, name="parttwin-sim-owner", daemon=True)

    # ------------------------------------------------------------------ public
    def start(self, timeout: float = 120.0) -> "SimulationCoordinator":
        self._thread.start()
        if not self.ready.wait(timeout):
            raise TimeoutError("simulation owner did not become ready")
        if self.failed is not None:
            raise RuntimeError(f"simulation start failed: {self.failed.message}\n{self.failed.detail}")
        return self

    def stop(self, timeout: float = 30.0) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        if self._thread.is_alive() and threading.current_thread() is not self._thread:
            self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def snapshot(self):
        return self._snapshot  # atomic reference read; snapshot is immutable

    def subscribe(self, fn) -> None:
        self._subs.append(fn)

    def subscribe_errors(self, fn) -> None:
        self._err_subs.append(fn)

    def joints(self):
        return self.driver.joints if self.driver else []

    def wait_for(self, predicate, timeout: float = 10.0):
        """Block until predicate(snapshot) is true (tests / scripted use)."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            s = self._snapshot
            if s is not None and predicate(s):
                return s
            time.sleep(0.01)
        raise TimeoutError("condition on published snapshot not met")

    # ---------------------------------------------------------------- commands
    def _next_req(self) -> int:
        self._req += 1
        return self._req

    def submit_joint(self, name: str, value: float) -> int:
        with self._cond:
            rid = self._next_req()
            self._joint_targets[name] = (float(value), rid)
            self._cond.notify_all()
            return rid

    def submit(self, kind: str, *args) -> int:
        with self._cond:
            if len(self._commands) >= self.MAX_COMMANDS:
                raise CommandQueueFull(f"command queue full ({self.MAX_COMMANDS}); simulation owner is behind")
            rid = self._next_req()
            self._commands.append((kind, args, rid))
            self._cond.notify_all()
            return rid

    def reset(self):
        return self.submit("reset")

    def play(self, joint: str | None = None):
        return self.submit("play", joint)

    def pause(self):
        return self.submit("pause")

    def step_playback(self, frames: int = 1):
        return self.submit("step", int(frames))

    def set_loop(self, loop: bool):
        return self.submit("loop", bool(loop))

    def set_speed(self, speed: float):
        return self.submit("speed", float(speed))

    # ------------------------------------------------------------ owner thread
    def _report(self, source: str, exc: BaseException | str) -> None:
        if isinstance(exc, BaseException):
            ev = ErrorEvent(time.time(), source, f"{type(exc).__name__}: {exc}", traceback.format_exc())
        else:
            ev = ErrorEvent(time.time(), source, str(exc))
        self.errors.append(ev)
        for fn in list(self._err_subs):
            try:
                fn(ev)
            except Exception:  # pragma: no cover - never let reporting kill the owner
                traceback.print_exc()

    def _publish(self, note: str = "") -> None:
        snap = self.driver.snapshot(self.mode, note=note, request_id=self._applied_req)
        self._snapshot = snap
        self.publish_count += 1
        self.history.append((snap.sim_time, snap.wall_time, snap.revision, snap.mode, snap.q.tolist()))
        for fn in list(self._subs):
            try:
                fn(snap)
            except Exception as exc:
                self._report("subscriber", exc)

    def _sweep_q(self, j) -> float:
        ph = self.playback.phase
        tri = 2 * ph if ph < 0.5 else 2 * (1 - ph)
        return j.lower + (j.upper - j.lower) * tri

    def _sweep_joint(self):
        name = self.playback.joint or (self.driver.joints[0].name if self.driver.joints else None)
        for j in self.driver.joints:
            if j.name == name:
                if not j.bounded:
                    raise ValueError(f"cannot sweep unbounded joint {name}")
                return j
        raise ValueError(f"unknown sweep joint {name!r}")

    def _advance_playback(self, frames: float) -> str:
        pb = self.playback
        j = self._sweep_joint()
        pb.phase += frames * self.tick_s * pb.speed / pb.period_s
        if pb.phase >= 1.0:
            if pb.loop:
                pb.phase %= 1.0
            else:
                pb.phase = 0.0
                pb.playing = False
        self.driver.set_joint_kinematic(j.name, self._sweep_q(j))
        return f"sweep {j.name}"

    def _apply(self, kind, args, rid) -> str:
        d, pb = self.driver, self.playback
        if kind == "reset":
            pb.playing = False
            pb.phase = 0.0
            d.reset_to_q0()
            return "reset to q0"
        if kind == "play":
            if args and args[0]:
                pb.joint = args[0]
            j = self._sweep_joint()
            q = d.get_q()[j.index]
            pb.phase = 0.5 * (q - j.lower) / (j.upper - j.lower) if j.upper > j.lower else 0.0  # rising edge
            pb.playing = True
            return f"playing sweep of {j.name}"
        if kind == "pause":
            pb.playing = False
            return "paused"
        if kind == "step":
            pb.playing = False
            return self._advance_playback(args[0])
        if kind == "loop":
            pb.loop = args[0]
            return ""
        if kind == "speed":
            if not 0.01 <= args[0] <= 20:
                raise ValueError("speed must be in [0.01, 20]")
            pb.speed = args[0]
            return ""
        raise ValueError(f"unknown command {kind!r} (the web viewer is kinematic only; "
                         "physics and robots are in `parttwin gui`)")

    def _run(self) -> None:
        try:
            self.driver = self._factory()
            self._publish("initial state")
        except BaseException as exc:
            self.failed = ErrorEvent(time.time(), "startup", f"{type(exc).__name__}: {exc}", traceback.format_exc())
            self.errors.append(self.failed)
            self.ready.set()
            return
        self.ready.set()
        next_tick = time.perf_counter()
        try:
            while True:
                with self._cond:
                    if not (self._stop or self._commands or self._joint_targets):
                        if self.playback.playing:
                            self._cond.wait(max(0.0, next_tick - time.perf_counter()))
                        else:
                            self._cond.wait()
                    if self._stop:
                        break
                    commands = list(self._commands)
                    self._commands.clear()
                    targets = dict(self._joint_targets)
                    self._joint_targets.clear()
                notes = []
                changed = False
                for kind, args, rid in commands:
                    try:
                        notes.append(self._apply(kind, args, rid))
                    except Exception as exc:
                        self._report(f"command:{kind}", exc)
                    self._applied_req = max(self._applied_req, rid)
                    changed = True
                if targets:
                    try:
                        if self.playback.playing:
                            self.playback.playing = False
                            notes.append("sweep paused by manual joint input")
                        q = self.driver.get_q()
                        for name, (v, _) in targets.items():
                            if name not in self.driver.joint_index:
                                raise KeyError(f"unknown joint {name!r}")
                            q[self.driver.joint_index[name]] = v
                        self.driver.set_q_kinematic(q)
                    except Exception as exc:
                        self._report("joint input", exc)
                    self._applied_req = max(self._applied_req, max(r for _, r in targets.values()))
                    changed = True
                now = time.perf_counter()
                if self.playback.playing and now >= next_tick:
                    try:
                        notes.append(self._advance_playback(1))
                    except Exception as exc:
                        self.playback.playing = False
                        self._report("animation", exc)
                    next_tick = now + self.tick_s
                    changed = True
                elif not self.playback.playing:
                    next_tick = now
                if changed:
                    try:
                        self._publish("; ".join(n for n in notes if n))
                    except Exception as exc:
                        self._report("publish", exc)
        finally:
            try:
                self.driver.close()
            except Exception as exc:
                self._report("shutdown", exc)
