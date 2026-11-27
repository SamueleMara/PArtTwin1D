"""Default ManiSkill GUI: real red fridge splats + real Doosan rig. Real window, PhysX, gsplat. No mouse input.

Opt-in:  PARTTWIN_RUN_GUI_TESTS=1 python -m pytest -v tests/gui/test_maniskill_viewer_red_fridge.py
Needs the red fridge asset drive (SKIPPED otherwise).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import ROOT, requires_gui

ASSET = Path("/media/samuelemara/Extreme SSD/Samuele/results_11_10_26/ours_phase45_cautious_real_v2_sim_assets/"
             "red_fridge/final_red_fridge_episode_000000/visual/moving.ply")
pytestmark = [requires_gui, pytest.mark.gui,
              pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
                                 reason="needs a desktop display for the SAPIEN viewer window"),
              pytest.mark.skipif(not ASSET.is_file(), reason="red fridge asset not mounted")]
CFG = ROOT / "configs" / "real" / "red_fridge_doosan.yaml"
ART = ROOT / "outputs" / "test_artifacts"


def rgb(app):
    return np.asarray(app.window.get_picture("Color"))[..., :3]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from parttwin1d.config import load_config
    from parttwin1d.viewer.maniskill_viewer import ManiSkillGaussianViewer

    a = ManiSkillGaussianViewer(load_config(CFG), width=960, height=720, out_dir=tmp_path_factory.mktemp("rf"))
    for _ in range(5):
        a.frame()
    yield a
    a.close()


def test_fridge_splats_and_doosan_from_real_cameras(app):
    from PIL import Image

    from parttwin1d.rendering.observations import rgb_uint8

    assert app.driver.robot.uid == "doosan_m0609_pointed_tip"
    ART.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(app.cfg.cameras):
        app.camera_index = i
        app.snap_to_camera()
        for _ in range(2):
            app.frame()
        img = rgb(app)
        Image.fromarray(rgb_uint8(img)).save(ART / f"maniskill_viewer_red_fridge_{c.name}.png")
        red = (img[..., 0] > img[..., 1] + 0.2) & (img[..., 0] > img[..., 2] + 0.2)
        assert red.sum() > 5000, f"{c.name}: fridge splats missing ({int(red.sum())} red px)"
    app.free_camera()
    app.frame()
    assert not app.errors, app.errors


def test_door_physics_runs_in_gui(app):
    app.mode_index = 1
    app.run_physics = True
    q0 = app.driver.get_q().copy()
    for _ in range(20):
        app.frame()
    assert np.abs(app.driver.get_q() - q0).max() < 1e-3  # hinge friction holds the released door
    assert app.current_snapshot().sim_time > 0
    app.run_physics = False
    app.mode_index = 0
    app.build_panel()
    assert not app.errors, app.errors


def test_background_toggle(app):
    assert app.renderer.has_background and app.show_background
    app.camera_index = 1
    app.snap_to_camera()
    for _ in range(2):
        app.frame()
    with_bg = rgb(app).copy()
    app.show_background = False
    for _ in range(2):
        app.frame()
    without = rgb(app).copy()
    app.show_background = True
    app.frame()
    assert np.abs(with_bg - without).mean() > 0.05  # the room splats cover most of the view
    assert not app.errors, app.errors


def test_export_contains_the_robot(app):
    import json

    from PIL import Image

    from parttwin1d.assets.real_rig import load_episode
    from parttwin1d.robots.doosan import ik_ee_trajectory

    ep = load_episode("/media/samuelemara/Extreme SSD/Samuele/Backup_09_10_26/Sapien/output/real/"
                      "final_red_fridge_episode_000000")
    f = 192  # arm pushing the door: large in cam_001 / cam_002 in the real images
    q, *_ = ik_ee_trajectory(ep["ee_position_m"][: f + 1], ep["ee_rotvec_rad"][: f + 1],
                             seed=np.asarray(app.cfg.robot.initial_qpos))
    r = app.driver.robot
    r.set_q_kinematic(q[f])
    for _ in range(2):
        app.frame()
    out = app.export()
    for c in ("cam_001", "cam_002"):
        Image.open(out / f"{c}_rgb.png").save(ART / f"red_fridge_export_{c}_with_robot.png")
    robot_px = {}
    for c in app.cfg.cameras:
        md = json.loads((out / f"{c.name}_meta.json").read_text())
        assert md["robot"].startswith("SAPIEN"), md["robot"]
        a = np.load(out / f"{c.name}_arrays.npz")
        rid = list(md["link_names"]).index("robot")
        robot_px[c.name] = int((a["link_id"] == rid).sum())
        assert np.isfinite(a["depth"][a["link_id"] == rid]).all()
    # real-check at frame 192 measured 42 197 (cam_001) and 26 637 (cam_002) robot pixels
    assert robot_px["cam_001"] > 20000 and robot_px["cam_002"] > 10000, robot_px
    r.set_q_kinematic(r.q0)
    app.frame()
    assert not app.errors, app.errors
