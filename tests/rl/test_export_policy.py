"""T17: exported actor == eager actor, deterministic, bounded, no critic."""
import json

import torch


def test_export_roundtrip(tmp_path):
    from parttwin1d.rl.export_policy import export
    from parttwin1d.rl.networks import AsymmetricAgent

    torch.manual_seed(1)
    ag = AsymmetricAgent(35)
    pre = {"rgb": {"frame_stack": 3, "crop": {"size": [84, 84]}}}
    eq = export(ag, tmp_path, pre, {"type": "tcp_delta_position"})
    assert eq["max_abs_eager_vs_loaded"] == 0.0 and eq["deterministic_repeat"] == 0.0
    assert eq["finite"] and eq["bounded"] and eq["critic_parameters_in_export"] == 0
    m = torch.jit.load(str(tmp_path / "actor.pt"))
    rgb = torch.randint(0, 256, (2, 84, 84, 9), dtype=torch.uint8)
    pr = torch.randn(2, 22)
    with torch.no_grad():
        assert torch.equal(m(rgb, pr), ag.actor(rgb, pr).clamp(-1, 1))
    assert json.loads((tmp_path / "controller.json").read_text())["type"] == "tcp_delta_position"
