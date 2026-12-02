"""Optional second policy camera (configs/rl/red_fridge_task_two_cams.yaml): config inheritance, crop, actor
channel layout, export, and (GPU) the rendered two-view observation."""
import numpy as np
import pytest

from .conftest import ROOT, TASK, requires_gpu, run_check

TASK2 = ROOT / "configs" / "rl" / "red_fridge_task_two_cams.yaml"


def test_two_cam_task_differs_only_in_observation_views():
    from parttwin1d.rl.config import load_task, resolved

    a, b = resolved(load_task(TASK)), resolved(load_task(TASK2))
    assert {k for k in a if a[k] != b[k]} == {"observation"}
    oa, ob = dict(a["observation"]), dict(b["observation"])
    assert ob.pop("extra_views") == [{"camera": "cam_002", "roi_xywh": [190, 60, 420, 420]}]
    assert oa == ob


def test_two_cam_crops_inside_and_integer_scale():
    from parttwin1d.config import load_config
    from parttwin1d.rendering.cropped_camera import CropSpec
    from parttwin1d.rl.config import load_task

    task = load_task(TASK2)
    twin = load_config(task["twin_config"])
    crops = CropSpec.views_from_task(task)
    assert [c.camera for c in crops] == ["cam_001", "cam_002"]
    assert CropSpec.from_task(task) == crops[0] == CropSpec.from_task(load_task(TASK))
    for c in crops:
        cam = next(x for x in twin.cameras if x.name == c.camera)
        c.check_inside(cam.width, cam.height)
        assert c.w == c.h and c.w % c.W == 0  # exact block-mean real adapter
        with pytest.raises(ValueError):
            c.render_camera(next(x for x in twin.cameras if x.name != c.camera))


def test_view_validation(tmp_path):
    from parttwin1d.rl.config import RLConfigError, load_task

    bad = tmp_path / "t.yaml"
    for extra in ("[{camera: cam_001, roi_xywh: [0, 0, 84, 84]}]", "[{camera: cam_002}]"):
        (tmp_path / "red_fridge_task.yaml").write_text(TASK.read_text().replace(
            "twin_config: ../real/", f"twin_config: {ROOT / 'configs' / 'real'}/").replace(
            "sim_model_record: ../../", f"sim_model_record: {ROOT}/"))
        bad.write_text(f"extends: red_fridge_task.yaml\nobservation:\n  extra_views: {extra}\n")
        with pytest.raises(RLConfigError):
            load_task(bad)


def test_actor_view_split_and_shapes():
    import torch

    from parttwin1d.rl.networks import AsymmetricAgent

    S, V, H = 3, 2, 84
    one, two = AsymmetricAgent(35), AsymmetricAgent(35, views=V)
    assert not any("extra_encoders" in k for k in one.state_dict())  # single-camera checkpoints unchanged
    rgb = torch.zeros(4, H, H, 3 * S * V, dtype=torch.uint8)
    for s in range(S):
        for v in range(V):
            rgb[..., s * 3 * V + v * 3:s * 3 * V + v * 3 + 3] = 10 * s + v  # channel = s*3V + v*3 + c
    parts = two.actor.split_views(rgb)
    for v, x in enumerate(parts):
        assert x.shape == (4, H, H, 3 * S)
        for s in range(S):
            assert (x[..., 3 * s:3 * s + 3] == 10 * s + v).all()
    mu = two.actor(rgb, torch.zeros(4, 22))
    assert mu.shape == (4, 3) and torch.isfinite(mu).all()
    # the two encoders see different views: changing view 1 only changes the output through extra_encoders[0]
    rgb2 = rgb.clone()
    rgb2.reshape(4, H, H, S, V, 3)[..., 1, :] = 200
    assert not torch.allclose(two.actor(rgb2, torch.zeros(4, 22)), mu)


def test_export_two_views(tmp_path):
    import torch

    from parttwin1d.rendering.cropped_camera import CropSpec
    from parttwin1d.rl import observations as O
    from parttwin1d.rl.config import load_task
    from parttwin1d.rl.export_policy import export
    from parttwin1d.rl.networks import AsymmetricAgent

    crops = CropSpec.views_from_task(load_task(TASK2))
    pre = O.preprocessing_json(crops, 3, 10.0, 0.01, np.eye(3))
    assert pre["rgb"]["views"] == 2 and pre["rgb"]["cameras"] == ["cam_001", "cam_002"]
    eq = export(AsymmetricAgent(35, views=2), tmp_path, pre, {})
    assert eq["max_abs_eager_vs_loaded"] == 0.0 and eq["bounded"] and eq["critic_parameters_in_export"] == 0
    assert torch.load(tmp_path / "actor_state_dict.pt")["views"] == 2


@requires_gpu
def test_two_cam_observation():
    r = run_check("two_cams")
    assert r["views"] == 2 and r["cameras"] == ["cam_001", "cam_002"]
    assert r["rgb_shape"] == [3, 84, 84, 18] and r["action_shape"] == [3, 3] and r["finite"]
    for v in r["per_view"]:
        assert v["newest_matches_render"], v
        assert all(n > 0 for n in v["robot_pixels"]), v  # the robot is inside both ROIs
    assert r["split_ok"] and r["views_differ"]


@requires_gpu
def test_two_cam_crop_landmarks_subpixel():
    r = run_check("crop_projection_two_cams")
    assert set(r["per_view"]) == {"cam_001", "cam_002"} and all(r["per_view"].values()), r
    assert max(r["centroid_err_px"]) < 0.05, r
