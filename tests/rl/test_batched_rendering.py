"""T10 / T11: batched 3DGS == reference renderer; lossless culling / projection cache; per-env robot layer."""
from .conftest import requires_gpu, run_check


@requires_gpu
def test_batched_matches_reference():
    r = run_check("render")
    for p in r["vs_reference"]:
        assert p["rgb_mae_255"] <= 1.0 and p["psnr_db"] >= 40, p
        assert p["depth_max_err_m"] < 1e-4 and p["alpha_max_err"] < 1e-4, p
    assert r["cached_vs_full_rgb_max"] == 0.0 and r["cached_vs_full_alpha_max"] == 0.0
    assert min(r["different_poses_differ"]) > 0


@requires_gpu
def test_robot_layer_per_env():
    r = run_check("render")
    assert all(n > 0 for n in r["robot_mask_pixels"])
    assert all(r["robot_masks_pairwise_differ"])
    assert r["live_pose_vs_geometry_max"] < 1e-4
    assert r["composite_robot_pixels_win"] > 0
