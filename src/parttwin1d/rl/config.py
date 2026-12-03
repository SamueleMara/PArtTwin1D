"""RL configuration files: loading, validation (unknown keys are errors), resolution and fairness diff."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

TASK_KEYS = {"schema", "task_id", "twin_config", "asset", "joint", "static_link", "moving_link", "q_closed",
             "q_open_reference", "sim", "control", "push_region", "reset", "observation", "reward", "force",
             "success", "episode", "release_eval"}
TASK_SECTIONS = {
    "asset": {"expected_sha256", "sim_model_record"},
    "sim": {"backend", "sim_freq", "control_freq", "policy_freq", "contact_sampling"},
    "control": {"max_step_m", "tcp_orientation_rotvec", "workspace_lo", "workspace_hi", "ik_iters", "ik_damping",
                "ik_pos_tol_m", "ik_rot_tol_rad", "tracking_fail_rad"},
    "push_region": {"width_fraction", "height_range_m"},
    "reset": {"open_fraction", "standoff_m", "tangent_jitter_m", "manifest_size"},
    "observation": {"camera", "roi_xywh", "size", "frame_stack"},  # + optional extra_views
    "reward": {"w_progress", "w_reach", "w_success", "w_smooth", "w_time", "w_force", "w_unsafe", "sigma_m"},
    "force": {"validated", "tool_door_threshold_N", "unintended_threshold_N", "terminate_on_unsafe"},
    "success": {"q_tol_rad", "qvel_tol_rad_s", "hold_s"},
    "episode": {"horizon_s"},
    "release_eval": {"retract_m", "retract_s", "dwell_s"},
}
PPO_KEYS = {"schema", "algorithm", "num_envs", "num_eval_envs", "rollout_steps", "minibatch_size", "update_epochs",
            "learning_rate", "anneal_lr", "gamma", "gae_lambda", "clip_coef", "clip_vloss", "ent_coef", "vf_coef",
            "max_grad_norm", "normalize_advantages", "target_kl", "init_log_std", "reconfigure_every_rollouts",
            "eval_every_rollouts", "eval_episodes", "checkpoint_every_rollouts", "smoke_timesteps",
            "initial_training_budget", "full_training_budget", "seeds", "render_chunk"}
DR_KEYS = {"schema", "method", "physics_model", "parameters", "provenance", "publication_ready", "label"}
EVAL_KEYS = {"schema", "distributions", "episodes_per_distribution", "release", "record_video_episodes", "seed"}


class RLConfigError(ValueError):
    pass


def _load(path) -> dict:
    p = Path(path).resolve()
    if not p.is_file():
        raise RLConfigError(f"config not found: {p}")
    d = yaml.safe_load(p.read_text())
    if not isinstance(d, dict):
        raise RLConfigError(f"{p}: not a mapping")
    d["_path"] = str(p)
    return d


def _check(d: dict, allowed: set, name: str) -> None:
    extra = set(d) - allowed - {"_path"}
    if extra:
        raise RLConfigError(f"{name}: unknown keys {sorted(extra)} (allowed {sorted(allowed)})")


# optional keys: absent in the original position-control task (whose resolved configs stay unchanged)
OPTIONAL_SECTION_KEYS = {
    "observation": {"extra_views"},
    "control": {"mode", "max_speed_m_s", "max_acc_m_s2", "orientation_gain"},  # mode: tcp_delta_position | tcp_velocity
    # rest-to-rest: robot joint speed at the last step / at every step while the door is closed; door joint speed at
    # the last step
    "reward": {"w_final_qd", "w_closed_qd", "w_final_door_qd"},
    "force": {"source", "cost_cap"},       # threshold provenance (development, not validated) / per-step cost cap
    "success": {"robot_qd_tol_rad_s"},     # stable closure also needs the robot at rest
}
CONTROL_MODES = ("tcp_delta_position", "tcp_velocity")


def control_mode(task: dict) -> str:
    return task["control"].get("mode", "tcp_delta_position")


def force_penalties_enabled(task: dict) -> bool:
    """Force / unsafe terms are computed when the thresholds are validated or carry a declared source."""
    f = task["force"]
    return bool(f["validated"] or f.get("source"))


def _merge(base: dict, over: dict) -> dict:
    """Recursive mapping merge (``over`` wins; lists and scalars are replaced, not merged)."""
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _load_task_raw(path, depth: int = 0) -> dict:
    """Task YAML with ``extends: <file in the same directory>`` resolved (overrides merged over the base)."""
    d = _load(path)
    if "extends" not in d:
        return d
    if depth > 4:
        raise RLConfigError(f"{d['_path']}: extends chain too deep")
    p = Path(d["_path"])
    base_p = (p.parent / d.pop("extends")).resolve()
    if base_p.parent != p.parent:
        raise RLConfigError(f"{p}: extends must name a file in the same directory (relative paths stay valid)")
    out = _merge(_load_task_raw(base_p, depth + 1), d)
    out["_path"] = str(p)
    out["_extends"] = str(base_p)
    return out


def _check_views(obs: dict) -> None:
    views = [{"camera": obs["camera"], "roi_xywh": obs["roi_xywh"]}] + list(obs.get("extra_views", []))
    for i, v in enumerate(views):
        if not isinstance(v, dict) or set(v) != {"camera", "roi_xywh"} or len(v["roi_xywh"]) != 4:
            raise RLConfigError(f"task.observation view {i}: needs exactly camera + roi_xywh [u0, v0, w, h]")
    names = [v["camera"] for v in views]
    if len(set(names)) != len(names):
        raise RLConfigError(f"task.observation: duplicate cameras {names}")


def load_task(path) -> dict:
    d = _load_task_raw(path)
    _check(d, TASK_KEYS | {"_extends"}, "task")
    missing = TASK_KEYS - set(d)
    if missing:
        raise RLConfigError(f"task: missing keys {sorted(missing)}")
    for sec, keys in TASK_SECTIONS.items():
        _check(d[sec], keys | OPTIONAL_SECTION_KEYS.get(sec, set()), f"task.{sec}")
        miss = keys - set(d[sec])
        if miss:
            raise RLConfigError(f"task.{sec}: missing keys {sorted(miss)}")
    _check_views(d["observation"])
    base = Path(d["_path"]).parent
    d["twin_config"] = str((base / d["twin_config"]).resolve())
    d["asset"]["sim_model_record"] = str((base / d["asset"]["sim_model_record"]).resolve())
    s = d["sim"]
    if s["control_freq"] % s["policy_freq"] or s["sim_freq"] % s["control_freq"]:
        raise RLConfigError("sim: sim_freq / control_freq / policy_freq must divide exactly")
    if s["contact_sampling"] not in ("physics", "control"):
        raise RLConfigError("sim.contact_sampling: physics | control")
    if not 0 < d["reset"]["open_fraction"][0] <= d["reset"]["open_fraction"][1] <= 1:
        raise RLConfigError("reset.open_fraction must be within (0, 1]")
    if d["q_closed"] == d["q_open_reference"]:
        raise RLConfigError("q_closed == q_open_reference")
    f = d["force"]
    if (d["reward"]["w_force"] or d["reward"]["w_unsafe"] or f["terminate_on_unsafe"]) and not force_penalties_enabled(d):
        raise RLConfigError("force penalties / unsafe termination need force.validated: true or a force.source "
                            "(threshold provenance)")
    if force_penalties_enabled(d):
        for k in ("tool_door_threshold_N", "unintended_threshold_N"):
            if not isinstance(f[k], (int, float)) or f[k] <= 0:
                raise RLConfigError(f"force.{k}: positive number required when force terms are enabled")
    for k in OPTIONAL_SECTION_KEYS["reward"] & set(d["reward"]):
        if not isinstance(d["reward"][k], (int, float)) or d["reward"][k] < 0:
            raise RLConfigError(f"reward.{k}: non-negative number required")
    if f.get("cost_cap") is not None and (not isinstance(f["cost_cap"], (int, float)) or f["cost_cap"] <= 0):
        raise RLConfigError("force.cost_cap: positive number or null")
    c = d["control"]
    if control_mode(d) not in CONTROL_MODES:
        raise RLConfigError(f"control.mode: one of {CONTROL_MODES}")
    if control_mode(d) == "tcp_velocity":
        for k in ("max_speed_m_s", "max_acc_m_s2"):
            if not isinstance(c.get(k), (int, float)) or c[k] <= 0:
                raise RLConfigError(f"control.{k}: positive number required for control.mode tcp_velocity")
    elif {"max_speed_m_s", "max_acc_m_s2", "orientation_gain"} & set(c):
        raise RLConfigError("control.max_speed_m_s / max_acc_m_s2 / orientation_gain only apply to tcp_velocity")
    return d


def derived(task: dict) -> dict:
    s = task["sim"]
    repeat = s["control_freq"] // s["policy_freq"]
    hold = int(round(task["success"]["hold_s"] * s["policy_freq"]))
    horizon = int(round(task["episode"]["horizon_s"] * s["policy_freq"]))
    return {"action_repeat": repeat, "hold_steps": hold, "horizon_steps": horizon,
            "policy_dt": 1.0 / s["policy_freq"], "control_dt": 1.0 / s["control_freq"], "sim_dt": 1.0 / s["sim_freq"]}


def load_ppo(path) -> dict:
    d = _load(path)
    _check(d, PPO_KEYS, "ppo")
    batch = d["num_envs"] * d["rollout_steps"]
    if batch % d["minibatch_size"]:
        raise RLConfigError(f"ppo: num_envs * rollout_steps = {batch} not divisible by minibatch_size {d['minibatch_size']}")
    return d


def load_dr(path) -> dict:
    d = _load(path)
    _check(d, DR_KEYS, "dr")
    if d["method"] not in ("physics_informed", "broad_dr", "nominal", "spread_ablation"):
        raise RLConfigError(f"dr.method: unknown {d['method']!r}")
    if set(d["parameters"]) - {"J", "c", "friction"}:
        raise RLConfigError(f"dr.parameters: only J, c, friction, got {sorted(d['parameters'])}")
    return d


def load_eval(path) -> dict:
    d = _load(path)
    _check(d, EVAL_KEYS, "evaluation")
    return d


def resolved(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    out.pop("_path", None)
    out.pop("_extends", None)
    return out


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def fairness_diff(run_a: dict, run_b: dict) -> list[str]:
    """Keys that differ between two resolved run configs, excluding the allowed treatment keys.

    run = {"task": ..., "ppo": ..., "dr": ..., "run": {...}}; allowed to differ: the whole ``dr`` section, run ids,
    output paths and the method name. Everything else must be identical (returned list must be empty).
    """
    allowed_top = {"dr"}
    allowed_run = {"run_id", "out_dir", "method", "dr_config", "started", "wall_clock_s"}
    diffs = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if not path and k in allowed_top:
                    continue
                if path == ("run",) and k in allowed_run:
                    continue
                if k not in a or k not in b:
                    diffs.append("/".join(path + (k,)))
                else:
                    walk(a[k], b[k], path + (k,))
        elif a != b:
            diffs.append("/".join(path))

    walk(run_a, run_b, ())
    return diffs


def main(argv=None) -> int:
    """``python -m parttwin1d.rl.config --fairness RUN_A RUN_B``: T18 resolved-config diff (exit 1 if unfair)."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m parttwin1d.rl.config")
    ap.add_argument("--fairness", nargs=2, metavar=("RUN_A", "RUN_B"), required=True)
    a = ap.parse_args(argv)
    cfgs = [yaml.safe_load((Path(r) / "resolved_config.yaml").read_text()) for r in a.fairness]
    for c in cfgs:  # seeds may legitimately differ only when comparing different seeds; method-only diff otherwise
        c["run"].pop("labels", None)
    d = fairness_diff(*cfgs)
    print(json.dumps({"runs": a.fairness, "methods": [c["dr"]["method"] for c in cfgs], "differences": d,
                      "fair": not d}, indent=1))
    return 0 if not d else 1


if __name__ == "__main__":
    raise SystemExit(main())
