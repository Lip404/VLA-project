"""Official step budgets, with robocasa's registry replaced by a stub."""

from __future__ import annotations

import sys
import types

import pytest

from vla.sim import horizons


@pytest.fixture
def fake_registry(monkeypatch):
    """A stand-in for robocasa.utils.dataset_registry_utils.get_task_horizon."""
    table = {"OpenDrawer": 750, "DeliverStraw": 2550}

    def get_task_horizon(task):
        if task not in table:
            raise ValueError
        return table[task]

    mod = types.ModuleType("robocasa.utils.dataset_registry_utils")
    mod.get_task_horizon = get_task_horizon
    for name in ("robocasa", "robocasa.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "robocasa.utils.dataset_registry_utils", mod)
    return table


def test_official_chunk_is_sixteen():
    assert horizons.OFFICIAL_ACTION_STEPS == 16


def test_bare_task_name():
    assert horizons.bare_task_name("robocasa/OpenDrawer") == "OpenDrawer"
    assert horizons.bare_task_name("OpenDrawer") == "OpenDrawer"


def test_task_horizon_reads_the_registry(fake_registry):
    assert horizons.task_horizon("robocasa/DeliverStraw") == 2550


def test_unknown_task_raises_instead_of_guessing(fake_registry):
    with pytest.raises(ValueError, match="NoSuchTask"):
        horizons.task_horizon("NoSuchTask")


def test_explicit_budget_wins(fake_registry):
    assert horizons.resolve_max_steps("OpenDrawer", 123) == 123
    assert horizons.resolve_max_steps("OpenDrawer", None) == 750
