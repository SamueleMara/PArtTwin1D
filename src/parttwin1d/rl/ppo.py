"""Clipped PPO update (adapted from ManiSkill 3.0.1 ppo_rgb.py, Apache-2.0)."""
from __future__ import annotations

import torch
import torch.nn as nn


def ppo_update(agent, optimizer, buf, adv, ret, cfg: dict, generator=None) -> dict:
    """One PPO update over the buffer: ``update_epochs`` epochs of minibatches; early stop on target_kl."""
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
    stop = False
    epochs = 0
    for _ in range(cfg["update_epochs"]):
        epochs += 1
        for mb in buf.minibatches(adv, ret, cfg["minibatch_size"], generator):
            actor_obs = {"rgb": mb.get("rgb"), "proprio": mb["proprio"]}
            logp, ent, v = agent.evaluate(actor_obs, mb["critic"], mb["actions"])
            logratio = logp - mb["logp"]
            ratio = logratio.exp()
            with torch.no_grad():
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfrac = ((ratio - 1.0).abs() > cfg["clip_coef"]).float().mean()
            a = mb["adv"]
            if cfg["normalize_advantages"]:
                a = (a - a.mean()) / (a.std() + 1e-8)
            pg = torch.max(-a * ratio, -a * ratio.clamp(1 - cfg["clip_coef"], 1 + cfg["clip_coef"])).mean()
            if cfg.get("clip_vloss", False):
                v_clip = mb["values"] + (v - mb["values"]).clamp(-cfg["clip_coef"], cfg["clip_coef"])
                vl = 0.5 * torch.max((v - mb["ret"]) ** 2, (v_clip - mb["ret"]) ** 2).mean()
            else:
                vl = 0.5 * ((v - mb["ret"]) ** 2).mean()
            loss = pg - cfg["ent_coef"] * ent.mean() + cfg["vf_coef"] * vl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), cfg["max_grad_norm"])
            optimizer.step()
            for k, val in (("policy_loss", pg), ("value_loss", vl), ("entropy", ent.mean()), ("approx_kl", approx_kl),
                           ("clipfrac", clipfrac)):
                stats[k].append(float(val.detach()))
            if cfg.get("target_kl") is not None and approx_kl > cfg["target_kl"]:
                stop = True
                break
        if stop:
            break
    out = {k: (sum(v) / len(v) if v else float("nan")) for k, v in stats.items()}
    y, p = ret.flatten(), buf.values.flatten()
    var_y = y.var()
    out["explained_variance"] = float("nan") if var_y == 0 else float(1 - (y - p).var() / var_y)
    out["epochs"] = epochs
    out["early_stop_kl"] = stop
    out["log_std"] = agent.actor.log_std.detach().cpu().tolist()
    return out
