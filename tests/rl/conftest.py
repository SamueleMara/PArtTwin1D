"""RL test helpers. GPU checks run in subprocesses (tests/rl/_gpu_checks.py); opt-in PARTTWIN_RUN_GPU_TESTS=1."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TASK = ROOT / "configs" / "rl" / "red_fridge_task.yaml"
ASSET = ROOT / "assets" / "real_objects" / "final_red_fridge_episode_000000" / "v000"
RUN_GPU = os.environ.get("PARTTWIN_RUN_GPU_TESTS") == "1"
requires_gpu = pytest.mark.skipif(not RUN_GPU, reason="opt-in: set PARTTWIN_RUN_GPU_TESTS=1 (GPU PhysX + gsplat)")
requires_asset = pytest.mark.skipif(not ASSET.is_dir(), reason=f"authoritative asset not present: {ASSET}")

_cache: dict = {}


def run_check(name: str, timeout: int = 1800) -> dict:
    if name in _cache:
        return _cache[name]
    p = subprocess.run([sys.executable, str(ROOT / "tests" / "rl" / "_gpu_checks.py"), name], cwd=ROOT,
                       capture_output=True, text=True, timeout=timeout)
    line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("RESULT ")), None)
    assert p.returncode == 0 and line, f"{name} failed:\n{p.stderr[-3000:]}"
    _cache[name] = json.loads(line[len("RESULT "):])
    return _cache[name]
