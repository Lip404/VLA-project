"""Simulator-side helpers, tested with fake envs and policies (no simulator needed)."""

from __future__ import annotations

import numpy as np
import pytest

from vla.sim.instruction_catalog import (
    load_instruction_catalog, match_catalog_task, normalize_sentence)
from vla.sim.observations import (
    LANGUAGE_KEY, read_agentview_rgb, read_task_instruction)
from vla.sim.rollout import run_rollout
from vla.sim.success import check_env_success, episode_success
from vla.sim.trace_diagnostics import classify_subtask, probe_state


# ------------------------------------------------------------ observations
def test_instruction_prefers_the_official_key():
    obs = {"annotation.human.task_name": "name", LANGUAGE_KEY: "Open the cabinet."}
    assert read_task_instruction(obs) == "Open the cabinet."


def test_instruction_scan_beats_generic_annotation():
    # Deliberate fix over the old code, which returned the task *name* here.
    obs = {"foo.task_description": "scan hit", "annotation.human.task_name": "name"}
    assert read_task_instruction(obs) == "scan hit"


def test_generic_annotation_only_when_allowed():
    obs = {"annotation.human.task_name": "name"}
    assert read_task_instruction(obs) == "name"
    assert read_task_instruction(obs, fallback="fb", allow_generic_annotation=False) == "fb"
    assert read_task_instruction({}, fallback=None) is None


def test_agentview_rgb_handles_both_key_conventions():
    img = np.arange(12).reshape(2, 2, 3)
    assert np.array_equal(read_agentview_rgb({"video.robot0_agentview_right": img}), img)
    assert np.array_equal(read_agentview_rgb({"robot0_agentview_right_image": img}), img[::-1])
    assert read_agentview_rgb({}) is None


# ------------------------------------------------------------ success
class FakeEnv:
    """Minimal gym-like env: succeeds after `succeed_at` steps."""

    def __init__(self, succeed_at=None, end_at=None):
        self.succeed_at, self.end_at, self.t = succeed_at, end_at, 0
        self.unwrapped = self

    def _check_success(self):
        return self.succeed_at is not None and self.t >= self.succeed_at

    def step(self, action):
        self.t += 1
        ended = self.end_at is not None and self.t >= self.end_at
        return {"video.robot0_agentview_right": np.zeros((2, 2, 3))}, 0.0, ended, False, {}


class FakePolicy:
    def __init__(self):
        self.calls = []

    def act(self, obs, instruction):
        self.calls.append(instruction)
        return np.zeros((16, 12))


def test_check_env_success_variants():
    class ArrayEnv:
        def _check_success(self):
            return np.array([False, True])

    class BrokenEnv:
        def _check_success(self):
            raise RuntimeError("boom")

    assert check_env_success(ArrayEnv()) is True
    assert check_env_success(BrokenEnv()) is False
    assert check_env_success(object()) is False


def test_episode_success_prefers_info():
    env = FakeEnv()
    assert episode_success(env, {"success": True}) is True
    assert episode_success(env, {"success": False}) is False


# ------------------------------------------------------------ rollout
def _run(env, policy, **kw):
    return run_rollout(env, policy, {}, "do it", action_converter=lambda a: a, **kw)


def test_rollout_stops_on_success_and_replans_every_chunk():
    policy = FakePolicy()
    result = _run(FakeEnv(succeed_at=7), policy, max_steps=50, replan_steps=5)
    assert (result.success, result.outcome, result.steps) == (True, "success", 7)
    assert len(policy.calls) == 2          # steps 1-5 and 6-7


def test_rollout_reports_termination_and_budget():
    assert _run(FakeEnv(end_at=3), FakePolicy(), max_steps=50).outcome == "terminated"
    budget = _run(FakeEnv(), FakePolicy(), max_steps=12)
    assert (budget.success, budget.outcome, budget.steps) == (False, "max_steps", 12)


def test_rollout_hooks_and_frames():
    seen, after = [], []
    policy = FakePolicy()

    def before(step, _obs):
        seen.append(step)
        return step == 3                    # drop the queue at step 3

    result = _run(FakeEnv(), policy, max_steps=6, replan_steps=5,
                  collect_frames=True, before_step=before,
                  after_step=lambda s, o, i: after.append(s))
    assert seen == [1, 2, 3, 4, 5, 6]
    assert after == [1, 2, 3, 4, 5, 6]
    assert len(policy.calls) == 2           # step 1, and again after the clear at 3
    assert len(result.frames) == 6


# ------------------------------------------------------------ catalog
def test_normalize_sentence():
    assert normalize_sentence("  Pick   the Cup. ") == "pick the cup"


def test_match_catalog_task():
    catalog = {"OpenCabinet": "Open the cabinet door."}
    assert match_catalog_task("open the cabinet door", catalog) == "OpenCabinet"
    assert match_catalog_task("close it", catalog) is None


def test_missing_catalog_degrades_to_empty(tmp_path):
    assert load_instruction_catalog(str(tmp_path / "nope.json")) == {}


def test_shipped_catalog_has_the_18_atomic_tasks():
    catalog = load_instruction_catalog()
    assert len(catalog) == 18
    assert all(sentence.strip() for sentence in catalog.values())


# ------------------------------------------------------------ diagnostics
@pytest.mark.parametrize("text, label", [
    ("robot picks up the cup", "pick"),
    ("robot places the cup in the cabinet", "place"),
    ("open the cabinet door", "door_open"),
    ("close the drawer", "door_close"),
    ("robot moves towards the sink", "navigate"),
    ("dance", "unknown"),
    ("", "unknown"),
])
def test_classify_subtask(text, label):
    assert classify_subtask(text) == label


def test_probe_state_tolerates_missing_keys():
    assert probe_state({}) == {}
    probes = probe_state({"state.gripper_qpos": [0.0, 0.0]})
    assert probes["gripper_state"] == "closed"


# ------------------------------------------------------------ 65-task templates
def test_shipped_templates_cover_65_tasks_and_flag_the_18():
    import json

    from vla.paths import atomic_instruction_templates
    from vla.sim.instruction_catalog import load_instruction_templates

    templates = load_instruction_templates()
    assert len(templates) == 65 and all(templates.values())
    with open(atomic_instruction_templates(), encoding="utf-8") as f:
        flagged = [t for t in json.load(f)["tasks"] if t["in_atomic_seen_18"]]
    assert len(flagged) == 18


def test_every_captured_sentence_matches_its_template():
    from vla.sim.instruction_catalog import load_instruction_templates, template_regex

    templates = load_instruction_templates()
    for task, sentence in load_instruction_catalog().items():
        assert any(template_regex(t).match(sentence) for t in templates[task]), task


def test_fill_and_match_template():
    from vla.sim.instruction_catalog import (
        fill_template, match_template_task, template_placeholders)

    tpl = "Pick the {obj_lang} from the drawer and place it on the counter."
    assert template_placeholders(tpl) == ["obj_lang"]
    sentence = fill_template(tpl, {"obj_lang": "straw"})
    assert sentence == "Pick the straw from the drawer and place it on the counter."
    assert match_template_task(sentence, {"PickPlaceDrawerToCounter": [tpl]}) == \
        "PickPlaceDrawerToCounter"
    with pytest.raises(KeyError, match="obj_lang"):
        fill_template(tpl, {})
