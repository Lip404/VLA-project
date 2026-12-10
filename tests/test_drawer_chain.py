"""Chain predicates and sentences, tested against a fake env (no simulator)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from vla.sim.drawer_chain import drawer_open_fraction, stage1_done, stage_sentences


def fake_env(door_state, obj_lang="tongs"):
    drawer = SimpleNamespace(get_door_state=lambda env: door_state)
    unwrapped = SimpleNamespace(drawer=drawer, get_obj_lang=lambda obj_name: obj_lang)
    return SimpleNamespace(unwrapped=unwrapped)


@pytest.mark.parametrize("state, done", [
    ({"door": 1.0}, True),
    ({"door": 0.95}, True),
    ({"door": 0.949}, False),
    ({"door": 0.30}, False),
    ({"door": 0.0}, False),
])
def test_stage1_threshold_matches_open_drawer_rule(state, done):
    assert stage1_done(fake_env(state)) is done


def test_open_fraction_is_the_smallest_joint():
    assert drawer_open_fraction(fake_env({"a": 1.0, "b": 0.4})) == 0.4


def test_sentences_use_official_stage2_wording():
    s = stage_sentences(fake_env({"door": 0.0}, "measuring cup"), "Open the left drawer.")
    assert s["stage2"] == "Pick the measuring cup from the drawer and place it on the counter."
    assert s["whole"] == ("Open the left drawer, then pick the measuring cup from the drawer "
                          "and place it on the counter.")
