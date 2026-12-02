"""Actor-only export: TorchScript + state_dict + preprocessing / controller contracts, with an equivalence check.

    python -m parttwin1d.rl.export_policy --checkpoint runs/red_fridge/<method>/seed_1/checkpoints/best.pt

The exported module maps ``(rgb uint8 [B,84,84,9V], proprio float32 [B,22]) -> clip(mean, -1, 1)`` (deterministic,
bounded). It contains no critic parameters. ``actor_export/equivalence.json`` records the max |eager - exported|
on held-out observation tensors (must be 0 up to float tolerance).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn


class DeterministicActor(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, rgb: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        return self.actor(rgb, proprio).clamp(-1.0, 1.0)


def export(agent, out_dir, preprocessing: dict, controller: dict, *, sample_obs=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if agent.state_debug:
        raise ValueError("state-debug actors use privileged state and are not deployable; nothing exported")
    actor = DeterministicActor(agent.actor).eval().cpu()
    S = preprocessing["rgb"]["frame_stack"]
    V = preprocessing["rgb"].get("views", 1)
    H = W = preprocessing["rgb"]["crop"]["size"][0]
    g = torch.Generator().manual_seed(0)
    if sample_obs is None:
        rgb = torch.randint(0, 256, (8, H, W, 3 * S * V), dtype=torch.uint8, generator=g)
        prop = torch.randn(8, 22, generator=g)
    else:
        rgb, prop = sample_obs["rgb"].cpu(), sample_obs["proprio"].cpu()
    with torch.no_grad():
        scripted = torch.jit.trace(actor, (rgb, prop))
        e1, e2 = actor(rgb, prop), scripted(rgb, prop)
        e3 = actor(rgb, prop)
    scripted.save(str(out / "actor.pt"))
    torch.save({"actor": agent.actor.state_dict(), "frame_stack": S, "image_size": H, "views": V},
               out / "actor_state_dict.pt")
    (out / "preprocessing.json").write_text(json.dumps(preprocessing, indent=2))
    (out / "controller.json").write_text(json.dumps(controller, indent=2))
    loaded = torch.jit.load(str(out / "actor.pt"))
    with torch.no_grad():
        e4 = loaded(rgb, prop)
    eq = {"max_abs_eager_vs_traced": float((e1 - e2).abs().max()), "max_abs_eager_vs_loaded": float((e1 - e4).abs().max()),
          "deterministic_repeat": float((e1 - e3).abs().max()), "finite": bool(torch.isfinite(e4).all()),
          "bounded": bool((e4.abs() <= 1).all()), "n_samples": int(rgb.shape[0]),
          "critic_parameters_in_export": sum(1 for k in loaded.state_dict() if "critic" in k)}
    (out / "equivalence.json").write_text(json.dumps(eq, indent=2))
    return eq


def main(argv=None) -> int:
    from .networks import AsymmetricAgent

    ap = argparse.ArgumentParser(prog="python -m parttwin1d.rl.export_policy", description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    meta = ck["agent_meta"]
    agent = AsymmetricAgent(**meta)
    agent.load_state_dict(ck["agent"])
    out = a.out or a.checkpoint.parent.parent / "actor_export"
    eq = export(agent, out, ck["preprocessing"], ck["controller"])
    print(json.dumps(eq, indent=1))
    print(f"exported actor to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
