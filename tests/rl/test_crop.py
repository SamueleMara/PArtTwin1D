"""T09: crop geometry (K_crop = A K) and the shared real/sim preprocessing convention."""
import numpy as np
import pytest

from .conftest import TASK, requires_gpu, run_check


def test_crop_projection_equivalence():
    from parttwin1d.config import load_config
    from parttwin1d.rendering.cropped_camera import CropSpec, project
    from parttwin1d.rl.config import load_task

    task = load_task(TASK)
    twin = load_config(task["twin_config"])
    crop = CropSpec.from_task(task)
    cam = next(c for c in twin.cameras if c.name == crop.camera)
    crop.check_inside(cam.width, cam.height)
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-0.9, -0.3, 200), rng.uniform(-0.1, 0.6, 200), rng.uniform(0.0, 0.6, 200)]
    uv = project(cam.K, cam.T_world_camera, P)
    uv_c = project(crop.K_crop(cam.K), cam.T_world_camera, P)
    expected = (uv - [crop.u0, crop.v0]) * [crop.W / crop.w, crop.H / crop.h]
    assert np.abs(uv_c - expected).max() < 1e-9


def test_real_adapter_block_mean():
    from parttwin1d.rendering.cropped_camera import CropSpec, crop_resize_real

    crop = CropSpec("cam", 236, 139, 336, 336, 84, 84)
    img = np.zeros((480, 640, 3), np.uint8)
    img[139:143, 236:240] = 200  # exactly output pixel (0, 0)
    img[139 + 4 * 83:139 + 4 * 84, 236 + 4 * 83:236 + 4 * 84] = 100  # output pixel (83, 83)
    out = crop_resize_real(img, crop)
    assert out.shape == (84, 84, 3)
    assert (out[0, 0] == 200).all() and (out[83, 83] == 100).all() and out[1:83, 1:83].max() == 0
    with pytest.raises(ValueError):
        CropSpec("cam", 400, 200, 336, 336, 84, 84).check_inside(640, 480)


@requires_gpu
def test_gsplat_crop_landmarks_subpixel():
    r = run_check("crop_projection")
    assert max(r["centroid_err_px"]) < 0.05, r
