"""Learning curves: success rate vs training effort, physics_informed vs broad_dr.

    python -m parttwin1d.rl.plot_curves --runs-root runs/red_fridge --zoom 250000

Reads ``<runs-root>/<method>/seed_*/metrics.jsonl`` (training success per PPO iteration: stochastic policy, each
method's own physics distribution) and ``validation/validation.jsonl`` (deterministic policy, nominal physics).
Several seeds: mean line + min/max band. x range: first ``--zoom`` transitions (where the methods differ); the
JSON summary covers the whole run.
Writes ``<out>/success_vs_transitions.{png,pdf}`` and ``learning_curves.json`` (default out: <runs-root>/plots).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

METHODS = {"physics_informed": ("ours (identified-parameter DR)", "#257de0", "o"),
           "broad_dr": ("broad parameter DR", "#f47230", "s")}


def _jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def load(runs_root: Path) -> dict:
    out = {}
    for m in METHODS:
        seeds = sorted((runs_root / m).glob("seed_*"))
        tr, va = [], []
        for s in seeds:
            rows = _jsonl(s / "metrics.jsonl")
            if rows:
                tr.append((np.array([r["global_step"] for r in rows]),
                           np.array([r["train"]["success_rate"] for r in rows]),
                           np.array([r.get("wall_clock_s", np.nan) for r in rows])))
            v = _jsonl(s / "validation" / "validation.jsonl")
            if v:
                va.append((np.array([r["global_step"] for r in v]), np.array([r["success_rate"] for r in v])))
        if tr:
            n = min(len(t[0]) for t in tr)
            succ = np.stack([t[1][:n] for t in tr])
            out[m] = dict(seeds=[s.name for s in seeds], steps=tr[0][0][:n], mean=succ.mean(0), lo=succ.min(0),
                          hi=succ.max(0), steps_per_iter=int(tr[0][0][0]), val=va)
    return out


def first_reaching(steps, succ, level):
    i = np.flatnonzero(succ >= level)
    return int(steps[i[0]]) if i.size else None


def plot(data: dict, out: Path, zoom: int) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "legend.frameon": False})
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    summary = {}
    for k, (m, d) in enumerate(data.items()):
        label, color, marker = METHODS[m]
        sel = d["steps"] <= zoom
        x = d["steps"][sel] / 1e3
        if len(d["seeds"]) > 1:
            ax.fill_between(x, d["lo"][sel], d["hi"][sel], color=color, alpha=0.15, lw=0)
        ax.plot(x, d["mean"][sel], color=color, lw=2, marker=marker, ms=5, mec="white", mew=1.0, label=label)
        s95, s100 = (first_reaching(d["steps"], d["mean"], v) for v in (0.95, 1.0))
        spi = d["steps_per_iter"]
        after = d["mean"][d["steps"] >= s100] if s100 else np.array([])
        summary[m] = dict(seeds=d["seeds"], steps_per_iter=spi, first_95=s95, first_100=s100,
                          iter_95=s95 and s95 // spi, iter_100=s100 and s100 // spi,
                          min_train_success_after_first_100=float(after.min()) if after.size else None,
                          final_step=int(d["steps"][-1]), final_train_success=float(d["mean"][-1]),
                          validation_success_min=min((float(vr.min()) for _, vr in d["val"]), default=None),
                          validation_first_step=min((int(vs[0]) for vs, _ in d["val"]), default=None))
        if s95:
            ax.axvline(s95 / 1e3, color=color, lw=1, ls=":", zorder=0)
            ax.annotate(f"95 % at {s95 / 1e3:.0f}k (iter {s95 // spi})", (s95 / 1e3, 0.30 - 0.12 * k),
                        xytext=(4, 0), textcoords="offset points", fontsize=8, color="#191919")
    spi = next(iter(data.values()))["steps_per_iter"]
    top = ax.secondary_xaxis("top", functions=(lambda t: t * 1e3 / spi, lambda i: i * spi / 1e3))
    top.set_xlabel("PPO iteration", color="#666666")
    ax.set_xlim(0, zoom / 1e3)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_xlabel("environment transitions (thousands)")
    ax.set_ylabel("training success rate")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"success_vs_transitions.{ext}", dpi=200, bbox_inches="tight")
    (out / "learning_curves.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs-root", type=Path, default=Path("runs/red_fridge"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--zoom", type=int, default=250_000, help="x range (transitions)")
    a = ap.parse_args(argv)
    data = load(a.runs_root)
    if not data:
        raise SystemExit(f"no metrics.jsonl under {a.runs_root}/<method>/seed_*")
    out = a.out or a.runs_root / "plots"
    print(json.dumps(plot(data, out, a.zoom), indent=1))
    print(f"-> {out}/success_vs_transitions.png")


if __name__ == "__main__":
    main()
