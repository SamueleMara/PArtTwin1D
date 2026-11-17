"""Browser GUI with the Franka Panda in the scene (headless Chrome, live server, real PhysX).

Opt-in:  PARTTWIN_RUN_GUI_TESTS=1 python -m pytest -v tests/gui/test_gui_robot.py
No mouse/pointer injection: headless browser only.
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pytest

from tests.conftest import ROOT, requires_gui
from tests.gui.test_gui_browser import CHROME_ARGS, free_port, screenshot, settle, wait_until

pytestmark = [requires_gui, pytest.mark.gui]
CFG = ROOT / "configs" / "examples" / "hinged_box_panda.yaml"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    from parttwin1d.config import load_config
    from parttwin1d.viewer.server import GuiApp

    a = GuiApp(load_config(CFG), port=free_port(), out_dir=tmp_path_factory.mktemp("gui_robot"), verbose=False)
    yield a
    a.close()


@pytest.fixture(scope="module")
def page(app):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome", headless=True, args=CHROME_ARGS)
        pg = b.new_page(viewport={"width": 1400, "height": 900})
        pg.goto(app.url, wait_until="networkidle")
        init = np.asarray(app.server.initial_camera.position)
        wait_until(lambda: (e := app.render_cb.latest()) is not None
                   and np.allclose(np.array(e.c2w).reshape(4, 4)[:3, 3], init, atol=1e-3), msg="initial render")
        settle(app)
        yield pg
        b.close()


def robot_box(pg, label):
    sid = pg.locator("label", has_text=re.compile("^" + re.escape(label))).first.get_attribute("for")
    root = pg.locator(f"[id='{sid}']")
    return root.locator("xpath=..").get_by_role("textbox").first


def type_value(pg, label, value):
    box = robot_box(pg, label)
    box.fill(f"{value}")
    box.press("Enter")
    box.evaluate("e => e.blur()")


def test_robot_meshes_posed_from_physx(app, page):
    s = app.coordinator.snapshot()
    assert s.robot_uid == "panda" and s.robot_q is not None
    rv = app.robot_view
    assert rv is not None and len(rv.nodes) == 11 and not rv.skipped
    for link, node in rv.nodes.items():
        np.testing.assert_allclose(node.position, s.T_world_robot_link[link][:3, 3], atol=1e-6)
    assert app.render_cb.options.depth_every_frame  # robot vs splat occlusion while moving
    p = screenshot(page, "robot_initial", app)
    assert p.exists()


def test_robot_slider_teleports_in_kinematic_mode(app, page):
    r0 = app.coordinator.snapshot().robot_q.copy()
    type_value(page, "joint1 [rad]", 0.5)
    s = wait_until(lambda: (x := app.coordinator.snapshot()) and abs(x.robot_q[0] - 0.5) < 1e-4 and x,
                   msg="robot joint1 teleported")
    assert np.abs(s.robot_q[1:] - r0[1:]).max() < 1e-4  # other joints unchanged
    hand = app.robot_view.nodes["panda_hand"]
    np.testing.assert_allclose(hand.position, s.T_world_robot_link["panda_hand"][:3, 3], atol=1e-6)
    assert s.sim_time == 0.0  # kinematic: no time passes
    screenshot(page, "robot_joint1_0.5", app)


def test_robot_tracks_target_under_physics(app, page):
    app.coordinator.set_mode("dynamics")
    wait_until(lambda: app.coordinator.mode == "dynamics")
    app.coordinator.set_physics_running(True)
    type_value(page, "joint4 [rad]", -1.6)
    wait_until(lambda: abs(app.coordinator.snapshot().robot_q[3] + 1.6) < 5e-3, timeout=15,
               msg="joint4 tracked under PD")
    s = app.coordinator.snapshot()
    assert s.sim_time > 0 and s.robot_target[3] == pytest.approx(-1.6, abs=1e-6)
    assert len(app.coordinator.errors) == 0, [e.message for e in app.coordinator.errors]
    app.coordinator.set_physics_running(False)
    app.coordinator.set_mode("kinematic")
    app.coordinator.reset()
    wait_until(lambda: (x := app.coordinator.snapshot()) and x.mode == "kinematic"
               and np.abs(x.robot_q - app.coordinator.driver.robot.q0).max() < 1e-5, msg="reset")


def test_export_contains_robot_state(app, page):
    out = app.export_snapshot(None)
    d = json.loads((out / "state.json").read_text())
    rob = d["snapshot"]["robot"]
    assert rob["uid"] == "panda" and len(rob["q"]) == 9 and "panda_hand" in rob["T_world_link"]
    time.sleep(0.1)
