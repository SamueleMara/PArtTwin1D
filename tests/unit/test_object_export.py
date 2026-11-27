"""Real-object dynamics patch (examples/real/dynamics.yaml) and USD export."""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from parttwin1d.assets.object_export import apply_dynamics, com_lever, usd_payload, write_usd

URDF = """<?xml version="1.0"?>
<!-- provenance header -->
<robot name="t">
  <link name="static_link"><inertial><origin xyz="0 0 0"/><mass value="5"/>
    <inertia ixx="0.1" iyy="0.2" izz="0.3" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision name="body"><origin xyz="0 0 0.1"/><geometry><box size="0.3 0.3 0.2"/></geometry></collision></link>
  <link name="moving_link"><inertial><origin xyz="0.3 0.4 0.1"/><mass value="2"/>
    <inertia ixx="0.02" iyy="0.03" izz="0.01" ixy="0.001" ixz="0" iyz="0"/></inertial>
    <collision name="part"><origin xyz="0.3 0.4 0.1" rpy="0.4 -0.2 1.1"/><geometry><box size="0.2 0.1 0.02"/></geometry></collision></link>
  <joint name="articulation_joint" type="revolute"><parent link="static_link"/><child link="moving_link"/>
    <origin xyz="-0.3 0.2 0.15" rpy="-1.3 -0.05 1.7"/><axis xyz="0 0 1"/>
    <limit lower="-1.69" upper="0.23" effort="20" velocity="5"/><dynamics damping="0.02" friction="0.05"/></joint>
</robot>"""
SPEC = {"static_mass_kg": 1.0, "moving_mass_kg": 0.5, "friction": {"value": 2.0, "at": "part"},
        "damping": {"value": 1.0, "at": "part"}}


def test_dynamics_patch_converts_part_forces_and_is_idempotent(tmp_path):
    (tmp_path / "model.urdf").write_text(URDF)
    r = apply_dynamics(tmp_path, SPEC)
    assert r["lever_m"] == pytest.approx(0.5)                 # |(0.3, 0.4)|
    text = (tmp_path / "model.urdf").read_text()
    assert text.startswith('<?xml version="1.0"?>\n<!-- provenance header -->')
    robot = ET.fromstring(text)
    dyn = robot.find("joint/dynamics")
    assert float(dyn.get("friction")) == pytest.approx(1.0) and float(dyn.get("damping")) == pytest.approx(0.25)
    ml = [lk for lk in robot.findall("link") if lk.get("name") == "moving_link"][0]
    assert float(ml.find("inertial/mass").get("value")) == 0.5
    assert float(ml.find("inertial/inertia").get("ixx")) == pytest.approx(0.005)   # rescaled with the mass
    assert robot.find("joint/limit").attrib == {"lower": "-1.69", "upper": "0.23", "effort": "20", "velocity": "5"}
    apply_dynamics(tmp_path, SPEC)
    assert (tmp_path / "model.urdf").read_text() == text
    assert com_lever(robot) == pytest.approx(0.5)


def test_usd_roundtrip(tmp_path):
    pytest.importorskip("pxr")
    (tmp_path / "model.urdf").write_text(URDF)
    links = {"static_link": {"ply": "/x/static.ply", "T_link_ply": np.eye(4).tolist()},
             "moving_link": {"ply": "/x/moving.ply", "T_link_ply": np.diag([1.0, -1, -1, 1]).tolist()}}
    rb = write_usd(usd_payload(tmp_path / "model.urdf", links, np.eye(4)), tmp_path / "model.usd")
    j = rb["joints"]["articulation_joint"]
    assert j["lower"] == pytest.approx(math.degrees(-1.69), abs=1e-4) and j["upper"] == pytest.approx(math.degrees(0.23), abs=1e-4)
    assert j["drive"]["damping"] == pytest.approx(0.02 * math.pi / 180)
    assert rb["links"]["moving_link"]["mass"] == pytest.approx(2.0)
    assert rb["links"]["moving_link"]["T_link_ply"] == pytest.approx(np.diag([1.0, -1, -1, 1]).ravel().tolist())
    assert len(rb["collisions"]) == 2
