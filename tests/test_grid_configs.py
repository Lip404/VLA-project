"""Shipped experiment configs are well formed (no simulator needed)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = sorted((ROOT / "configs" / "experiments").glob("*.json"))


def _grid_module():
    spec = importlib.util.spec_from_file_location(
        "run_eval_grid", ROOT / "scripts" / "eval" / "run_eval_grid.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_is_valid(path, stub_heavy_imports):
    from vla.paths import GR00T_CHECKPOINTS

    cfg = json.loads(path.read_text(encoding="utf-8"))
    _grid_module().validate(cfg)
    for cond in cfg["conditions"]:
        assert cond.get("checkpoint", "atomic_seen") in GR00T_CHECKPOINTS
    assert cfg["name"] == path.stem


def test_fill_objects(stub_heavy_imports):
    from types import SimpleNamespace

    env = SimpleNamespace(unwrapped=SimpleNamespace(
        get_obj_lang=lambda obj_name: {"knife": "chef knife"}[obj_name]))
    out = _grid_module().fill_objects(
        "Pick the {obj:knife} from the drawer and place it on the counter.", env)
    assert out == "Pick the chef knife from the drawer and place it on the counter."
    assert "torch" in sys.modules  # stubbed, never really imported
