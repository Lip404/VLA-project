"""StateLogger against a fake env and a stubbed robocasa object_utils."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from vla.sim.state_logger import StateLogger, chain_hooks


@pytest.fixture
def fake_ou(monkeypatch):
    ou = types.ModuleType("robocasa.utils.object_utils")
    ou.check_obj_grasped = lambda env, name: name == "straw"
    ou.gripper_obj_far = lambda env, name: name != "straw"
    pkg = types.ModuleType("robocasa.utils")
    pkg.object_utils = ou
    monkeypatch.setitem(sys.modules, "robocasa", types.ModuleType("robocasa"))
    monkeypatch.setitem(sys.modules, "robocasa.utils", pkg)
    monkeypatch.setitem(sys.modules, "robocasa.utils.object_utils", ou)
    return ou


def fake_env():
    xpos = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    drawer = SimpleNamespace(get_door_state=lambda env: {"joint": 0.42})
    u = SimpleNamespace(
        objects={"straw": SimpleNamespace(name="straw_main"),
                 "glass_cup": SimpleNamespace(name="cup_main")},
        obj_body_id={"straw_main": 1, "cup_main": 2},
        sim=SimpleNamespace(data=SimpleNamespace(body_xpos=xpos)),
        drawer=drawer,
    )
    return SimpleNamespace(unwrapped=u)


def test_snapshot_reads_objects_and_fixtures(fake_ou):
    logger = StateLogger(fake_env(), every=1, fixtures=("drawer", "missing"))
    row = logger.record(7, {"state.gripper_qpos": [0.0, 0.0]})
    assert row["step"] == 7
    assert row["objects"]["straw"] == {"pos": [1.0, 2.0, 3.0], "grasped": True,
                                       "gripper_far": False}
    assert row["objects"]["glass_cup"]["pos"] == [4.0, 5.0, 6.0]
    assert row["fixtures"]["drawer"] == {"joint": 0.42}
    assert row["fixtures"]["missing"] == {"error": "AttributeError"}
    assert row["robot"]["gripper_state"] == "closed"


def test_period_and_tracked_subset(fake_ou):
    logger = StateLogger(fake_env(), every=5, objects=["straw"])
    for step in range(1, 12):
        logger(step, {}, {})
    assert [r["step"] for r in logger.rows] == [5, 10]
    assert list(logger.rows[0]["objects"]) == ["straw"]


def test_errors_are_logged_not_raised(fake_ou):
    logger = StateLogger(fake_env(), objects=["ghost"])
    row = logger.record(1)
    assert row["objects"]["ghost"]["pos_error"] == "KeyError"


def test_chain_hooks():
    calls = []
    hook = chain_hooks(None, lambda s, o, i: calls.append(("a", s)),
                       lambda s, o, i: calls.append(("b", s)))
    hook(3, {}, {})
    assert calls == [("a", 3), ("b", 3)]
    assert chain_hooks(None) is None
