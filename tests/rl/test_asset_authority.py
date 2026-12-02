"""T01: asset authority (hashes, identified-vs-sim consistency, publication gate, fail closed)."""
import shutil

import pytest

from .conftest import ASSET, TASK, requires_asset


@requires_asset
def test_authoritative_asset_passes_and_publication_is_blocked():
    from parttwin1d.rl.config import load_task
    from parttwin1d.rl.preflight import asset_manifest

    m, problems, pub = asset_manifest(load_task(TASK), ASSET, {"physics_informed": {"publication_ready": False}})
    assert problems == []
    assert all(v.get("ok", True) for v in m["files"].values())
    assert m["physics"]["J_axis_kg_m2"]["value"] == pytest.approx(0.3809262324852183, rel=1e-9)
    # the sim URDF stores the damping with 10 significant digits (0.0381980558)
    assert m["physics"]["damping_N_m_s_rad"]["value"] == pytest.approx(0.038198055845726685, rel=1e-8)
    assert m["joint"]["q_closed"] == pytest.approx(m["joint"]["limits_rad"][0])
    assert any("PHYSICAL_TWIN" in p for p in pub) and any("publication_ready" in p for p in pub)


@requires_asset
def test_tampered_asset_fails_closed(tmp_path):
    from parttwin1d.rl.config import load_task
    from parttwin1d.rl.preflight import asset_manifest

    fake = tmp_path / "v000"
    shutil.copytree(ASSET, fake)
    with open(fake / "model.urdf", "a") as f:
        f.write("\n<!-- modified -->\n")
    _, problems, _ = asset_manifest(load_task(TASK), fake)
    assert any("model.urdf" in p and "sha256" in p for p in problems)
    (fake / "STATUS.json").unlink()
    _, problems, _ = asset_manifest(load_task(TASK), fake)
    assert any("STATUS.json" in p for p in problems)


def test_missing_asset_root_is_an_error(monkeypatch):
    from parttwin1d.rl.preflight import resolve_asset_root

    monkeypatch.delenv("PARTTWIN_FRIDGE_ASSET", raising=False)
    with pytest.raises(SystemExit):
        resolve_asset_root(None)


def test_force_terms_need_validation(tmp_path):
    import yaml

    from parttwin1d.rl.config import RLConfigError, load_task

    d = yaml.safe_load(TASK.read_text())
    d["reward"]["w_force"] = 1.0
    d["twin_config"] = str((TASK.parent / d["twin_config"]).resolve())
    d["asset"]["sim_model_record"] = str((TASK.parent / d["asset"]["sim_model_record"]).resolve())
    p = tmp_path / "t.yaml"
    p.write_text(yaml.safe_dump(d))
    with pytest.raises(RLConfigError):
        load_task(p)
