"""The train/val split keeps every episode on one side."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "data" / "04_split_train_val.py"


def _load():
    spec = importlib.util.spec_from_file_location("split_train_val", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows(n_episodes):
    return [{"episode_id": f"episode_{i:06d}", "view_name": view}
            for i in range(n_episodes) for view in ("left", "right")]


def test_no_episode_on_both_sides():
    mod = _load()
    train, val = mod.split_by_episode(_rows(100), 0.1, 42)
    train_ids = {r["episode_id"] for r in train}
    val_ids = {r["episode_id"] for r in val}
    assert not train_ids & val_ids
    assert len(val_ids) == 10 and len(train_ids) == 90
    assert len(train) + len(val) == 200


def test_split_is_deterministic():
    mod = _load()
    assert mod.split_by_episode(_rows(30), 0.1, 42) == mod.split_by_episode(_rows(30), 0.1, 42)
