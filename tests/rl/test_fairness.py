"""T18: resolved configs of the two methods may differ only in the physical distribution and run identity."""


def test_fairness_diff_rules():
    from parttwin1d.rl.config import fairness_diff

    a = {"task": {"x": 1}, "ppo": {"lr": 1}, "dr": {"method": "physics_informed"}, "run": {"run_id": "a", "seed": 1}}
    b = {"task": {"x": 1}, "ppo": {"lr": 1}, "dr": {"method": "broad_dr"}, "run": {"run_id": "b", "seed": 1}}
    assert fairness_diff(a, b) == []
    b2 = {**b, "ppo": {"lr": 2}}
    assert fairness_diff(a, b2) == ["ppo/lr"]
    b3 = {**b, "run": {"run_id": "b", "seed": 2}}
    assert fairness_diff(a, b3) == ["run/seed"]


def test_smoke_runs_differ_only_in_physics():
    """T18 on the actual smoke runs (skipped until both exist)."""
    import pytest
    import yaml

    from parttwin1d.rl.config import fairness_diff

    from .conftest import ROOT

    runs = [ROOT / "runs" / "red_fridge_smoke" / m / "seed_1" / "resolved_config.yaml" for m in ("physics_informed", "broad_dr")]
    if not all(p.is_file() for p in runs):
        pytest.skip("smoke runs not present")
    a, b = (yaml.safe_load(p.read_text()) for p in runs)
    assert a["dr"]["method"] != b["dr"]["method"]
    assert fairness_diff(a, b) == []
