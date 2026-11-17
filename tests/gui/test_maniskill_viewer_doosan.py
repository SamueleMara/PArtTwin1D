"""Default ManiSkill GUI with the real Doosan rig config: real window, PhysX, gsplat. No mouse input.

Opt-in:  PARTTWIN_RUN_GUI_TESTS=1 python -m pytest -v tests/gui/test_maniskill_viewer_doosan.py
"""
from __future__ import annotations

import os

import numpy as np
import pytest

from tests.conftest import ROOT, requires_gui

pytestmark = [requires_gui, pytest.mark.gui,
              pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")),
                                 reason="needs a desktop display for the SAPIEN viewer window")]
CFG = ROOT / "configs" / "real" / "final_rig_doosan.yaml"
ART = ROOT / "outputs" / "test_artifacts"


def rgb(app):
    return np.asarray(app.window.get_picture("Color"))[..., :3]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from parttwin1d.config import load_config
    from parttwin1d.viewer.maniskill_viewer import ManiSkillGaussianViewer

    a = ManiSkillGaussianViewer(load_config(CFG), width=960, height=720, out_dir=tmp_path_factory.mktemp("msd"))
    for _ in range(5):
        a.frame()
    yield a
    a.close()


def test_doosan_rendered_with_splats(app):
    r = app.driver.robot
    assert r.uid == "doosan_m0609_pointed_tip" and [j.name for j in r.joints] == [f"joint_{i}" for i in range(1, 7)]
    assert np.abs(r.get_q() - np.asarray(app.cfg.robot.initial_qpos)).max() < 1e-5
    app.show_gaussians = False
    app.frame()
    img = rgb(app)
    bg = np.median(img.reshape(-1, 3), axis=0)
    assert int((np.abs(img - bg).sum(-1) > 0.15).sum()) > 2000, "Doosan not rendered by SAPIEN"
    app.show_gaussians = True
    app.frame()
    assert not app.errors, app.errors


def test_snap_to_each_real_camera(app):
    from PIL import Image

    from parttwin1d.rendering.observations import rgb_uint8

    ART.mkdir(parents=True, exist_ok=True)
    assert [c.name for c in app.cfg.cameras] == ["cam_000", "cam_001", "cam_002"]
    for i, c in enumerate(app.cfg.cameras):
        app.camera_index = i
        app.snap_to_camera()
        for _ in range(2):
            app.frame()
        Image.fromarray(rgb_uint8(rgb(app))).save(ART / f"maniskill_viewer_doosan_{c.name}.png")
    app.free_camera()
    app.frame()
    assert app.build_panel() and not app.errors, app.errors
