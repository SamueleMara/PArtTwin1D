"""Default ManiSkill GUI with the Franka Panda: real window, PhysX, gsplat. No mouse input.

Opt-in:  PARTTWIN_RUN_GUI_TESTS=1 python -m pytest -v tests/gui/test_maniskill_viewer_robot.py
"""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

from tests.conftest import ROOT, requires_gui

pytestmark = [requires_gui, pytest.mark.gui,
              pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
                                 reason="needs a desktop display for the SAPIEN viewer window")]
CFG = ROOT / "configs" / "examples" / "hinged_box_panda.yaml"
ART = ROOT / "outputs" / "test_artifacts"


def frame(app, n=1):
    for _ in range(n):
        app.frame()


def rgb(app):
    return np.asarray(app.window.get_picture("Color"))[..., :3]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from parttwin1d.config import load_config
    from parttwin1d.viewer.maniskill_viewer import ManiSkillGaussianViewer

    a = ManiSkillGaussianViewer(load_config(CFG), width=960, height=720, out_dir=tmp_path_factory.mktemp("msr"))
    frame(a, 5)
    yield a
    a.close()


def test_robot_and_splats_in_one_frame(app):
    assert app.env.agent is not None and app.driver.robot.uid == "panda"
    img = rgb(app)
    red = (img[..., 0] > 0.6) & (img[..., 1] < 0.4) & (img[..., 2] < 0.4)
    bg = np.median(img.reshape(-1, 3), axis=0)
    app.show_gaussians = False
    frame(app, 2)
    no_splat = rgb(app)
    robot_px = int((np.abs(no_splat - bg).sum(-1) > 0.15).sum())  # SAPIEN-rendered robot meshes
    app.show_gaussians = True
    frame(app, 2)
    assert red.sum() > 1000, "door splats missing"
    assert robot_px > 2000, "robot not rendered by SAPIEN"
    from PIL import Image

    from parttwin1d.rendering.observations import rgb_uint8

    ART.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb_uint8(rgb(app))).save(ART / "maniskill_viewer_panda.png")
    assert not app.errors, app.errors


def test_panel_builds_with_robot_section(app):
    wins = app.build_panel()
    assert wins and not app.errors


def test_robot_slider_kinematic_teleport(app):
    before = rgb(app).copy()
    app.set_robot_joint("panda_joint1", 0.5)
    frame(app, 2)
    r = app.driver.robot
    assert abs(r.get_q()[0] - 0.5) < 1e-5 and app.current_snapshot().sim_time == 0.0
    assert np.abs(rgb(app) - before).mean() > 1e-3  # SAPIEN re-rendered the moved arm
    app.robot_initial_pose()
    frame(app, 1)
    assert np.abs(r.get_q() - r.q0).max() < 1e-5


def test_robot_tracks_target_under_physics(app):
    app.mode_index = 1  # dynamics: robot holds its pose, door is a free joint
    r = app.driver.robot
    q_hold = r.get_q().copy()
    app.run_physics = True
    frame(app, 10)
    assert np.abs(r.get_q() - q_hold).max() < 1e-3  # holds under PD (no sag/jump)
    app.set_robot_joint("panda_joint4", -1.6)
    t0 = time.time()
    while abs(r.get_q()[3] + 1.6) > 5e-3 and time.time() - t0 < 10:
        frame(app, 1)
    assert abs(r.get_q()[3] + 1.6) < 5e-3
    assert app.current_snapshot().sim_time > 0
    app.run_physics = False
    app.mode_index = 0
    app.reset()
    frame(app, 1)
    assert not app.errors, app.errors
