"""Background placement through the mapped camera (no simulator / GPU)."""
import json

import numpy as np
import pytest
import yaml

from parttwin1d.assets.background import load_background_spec, place_background
from parttwin1d.geometry.se3 import validate_se3


def _rt(axis, deg, t):
    from scipy.spatial.transform import Rotation

    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()
    T[:3, 3] = t
    return T


@pytest.fixture()
def spec(tmp_path):
    cams = {"cam_000": _rt([0, 0, 1], 30, [-0.55, -0.5, 0.67]), "cam_002": _rt([1, 0, 0], -100, [-0.9, -0.47, 0.42])}
    asset = tmp_path / "bg"
    (asset / "pc").mkdir(parents=True)
    (asset / "pc" / "point_cloud.ply").write_bytes(b"ply\n")
    (asset / "cameras.json").write_text(json.dumps([{"img_name": f"{n}/frame_000000.png", "rotation": T[:3, :3].tolist(),
                                                      "position": T[:3, 3].tolist()} for n, T in cams.items()]))
    (tmp_path / "bg.yaml").write_text(yaml.safe_dump({
        "asset_dir": "bg", "ply": "pc/point_cloud.ply", "cameras_json": "cameras.json",
        "camera_map": {"cam_000": "cam_001", "cam_002": "cam_002"}, "anchor": "cam_001",
        "moved_camera_threshold": {"translation_m": 0.10, "rotation_deg": 10.0}}))
    return load_background_spec(tmp_path / "bg.yaml"), cams


def test_names_are_mapped_and_rig_registration_is_recovered(spec):
    s, cams = spec
    G = _rt([0.3, 0.2, 1.0], 3.6, [-0.02, -0.023, 0.038])
    rig = {"cam_000": _rt([0, 0, 1], 180, [0.2, 0.4, 0.38]), "cam_001": G @ cams["cam_000"], "cam_002": G @ cams["cam_002"]}
    T, rep = place_background(s, rig)
    validate_se3(T)
    assert rep["method"] == "camera_anchor" and rep["background_name_of_anchor"] == "cam_000"
    assert np.allclose(T, G, atol=1e-12)
    assert rep["checks"]["cam_002"]["camera_rotation_change_deg"] < 1e-6


def test_moved_rig_falls_back_to_identity_with_warning(spec):
    s, cams = spec
    rig = {"cam_001": cams["cam_000"], "cam_002": _rt([0, 1, 0], 28, [0.1, 0.2, 0.0]) @ cams["cam_002"]}
    T, rep = place_background(s, rig)
    assert rep["method"] == "base_link_identity_fallback" and "warning" in rep
    assert np.allclose(T, np.eye(4))


def test_missing_anchor_camera_is_an_error(spec):
    s, cams = spec
    with pytest.raises(ValueError, match="anchor"):
        place_background(s, {"cam_002": cams["cam_002"]})


def test_object_support_point_is_the_centre_of_the_lowest_face(tmp_path):
    from parttwin1d.assets.background import object_support_point

    urdf = tmp_path / "m.urdf"
    urdf.write_text("""<robot name="r"><link name="base">
      <collision><origin xyz="0 0 0.5"/><geometry><box size="0.4 0.4 0.02"/></geometry></collision>
      <collision><origin xyz="0.1 0.2 -0.07"/><geometry><box size="0.3 0.3 0.02"/></geometry></collision>
    </link><link name="door"/><joint name="j" type="revolute"><parent link="base"/><child link="door"/>
    <axis xyz="0 0 1"/><limit lower="0" upper="1" effort="1" velocity="1"/></joint></robot>""")
    p = object_support_point(urdf)
    assert np.allclose(p, [0.1, 0.2, -0.08])
    T = np.eye(4)
    T[2, 3] = 0.25
    assert np.allclose(object_support_point(urdf, T), [0.1, 0.2, 0.17])


def test_tilted_thin_floor_uses_one_planar_face_not_four_lowest_vertices(tmp_path):
    from scipy.spatial.transform import Rotation
    from parttwin1d.assets.background import object_support_face

    urdf = tmp_path / "tilted.urdf"
    urdf.write_text('<robot name="r"><link name="base"><collision name="floor">'
                    '<origin xyz="0.1 0.2 0.3" rpy="0.12 -0.08 0.3"/>'
                    '<geometry><box size="0.4 0.5 0.02"/></geometry></collision></link></robot>')
    root = _rt([0, 0, 1], 20, [.2, -.1, .05])
    face = object_support_face(urdf, root)
    R = root[:3, :3] @ Rotation.from_euler("xyz", [.12, -.08, .3]).as_matrix()
    expected = root[:3, :3] @ [.1, .2, .3] + root[:3, 3] - .01 * R[:, 2]
    assert np.allclose(face["point"], expected)
    assert np.allclose(face["normal"], R[:, 2])
    assert np.max(np.abs((np.array(face["corners"]) - expected) @ R[:, 2])) < 1e-14


@pytest.mark.parametrize("tilt", [0.0, 0.10])
def test_grounding_aligns_whole_plane_and_preserves_object_frame(tmp_path, monkeypatch, tilt):
    import parttwin1d.assets.background as bg

    urdf = tmp_path / "floor.urdf"
    urdf.write_text(f'<robot name="r"><link name="base"><collision name="floor">'
                    f'<origin xyz="0.1 0.2 0.3" rpy="{tilt} 0 0"/>'
                    '<geometry><box size="0.4 0.5 0.02"/></geometry></collision></link></robot>')
    initial = _rt([0, 1, 0], -1, [.02, -.03, .18])
    root = np.eye(4)
    original = initial.copy()

    def plane_height(ply, T, xy, **kwargs):
        normal = T[:3, :3] @ [0., 0., 1.]
        point = T[:3, 3]
        z = point[2] - np.dot(normal[:2], np.asarray(xy) - point[:2]) / normal[2]
        return dict(z=float(z), normal=normal.tolist(), tilt_deg=1.)

    monkeypatch.setattr(bg, "table_height", plane_height)
    T, report = bg.ground_on_object("unused.ply", initial, urdf, root)
    face = bg.object_support_face(urdf, root)
    normal = T[:3, :3] @ [0., 0., 1.]
    assert np.allclose(normal, face["normal"], atol=1e-12)
    assert np.max(np.abs((np.array(face["corners"]) - T[:3, 3]) @ normal)) < 1e-12
    assert report["aligned_plane_max_corner_distance_m"] < 1e-12
    assert abs(report["residual_m"]) < 1e-12
    np.testing.assert_array_equal(initial, original)
    np.testing.assert_array_equal(root, np.eye(4))
    validate_se3(T)
