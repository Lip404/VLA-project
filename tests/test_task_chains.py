"""Chain specs and oracle switching, with fake envs and policies (no simulator)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from vla.sim import task_chains as tc


class CounterEnv:
    """Env whose time `t` drives every predicate; success after `succeed_at` steps."""

    def __init__(self, succeed_at=None):
        self.t, self.succeed_at = 0, succeed_at
        self.unwrapped = self

    def _check_success(self):
        return self.succeed_at is not None and self.t >= self.succeed_at

    def step(self, action):
        self.t += 1
        return {}, 0.0, False, False, {}


class SentencePolicy:
    def __init__(self):
        self.sentences = []

    def act(self, obs, instruction):
        self.sentences.append(instruction)
        return np.zeros((16, 12))


def spec(*stage_ends, edited_last=False):
    stages = [tc.Stage(f"Atomic{i}", official=lambda e, i=i: f"do {i}",
                       done=lambda e, end=end: e.t >= end)
              for i, end in enumerate(stage_ends)]
    if edited_last:
        stages[-1].edited = lambda e: "do it exactly"
        stages[-1].edited_done = tc.env_success
    return tc.ChainSpec("Fake", "FakeEnv", stages)


def run(env, s, **kw):
    import vla.sim.rollout as rollout_mod

    kw.setdefault("budget", 100)
    kw.setdefault("replan_steps", 4)
    original = rollout_mod._default_action_converter
    rollout_mod._default_action_converter = lambda: (lambda a: a)
    try:
        return tc.run_chain(env, SentencePolicy(), {}, s, **kw)
    finally:
        rollout_mod._default_action_converter = original


def test_switches_when_each_stage_predicate_holds():
    result = run(CounterEnv(), spec(5, 12))
    assert result.stage_ok == [True, True]
    assert result.stage_steps == [5, 7]
    assert result.steps == 12 and result.relaxed_success
    assert result.strict_success is False   # env never reports success here


def test_budget_is_shared_and_a_failed_stage_stops_the_chain():
    result = run(CounterEnv(), spec(5, 500, 600), budget=30)
    assert result.stage_ok == [True, False]
    assert result.steps == 30 and not result.relaxed_success


def test_hooks_see_chain_steps_and_stage_starts():
    seen, starts = [], []
    run(CounterEnv(), spec(3, 6), after_step=lambda s, o, i: seen.append(s),
        before_stage=lambda i, e: starts.append((i, e.t)))
    assert starts == [(0, 0), (1, 3)]
    assert seen == [1, 2, 4, 5]          # success steps are not hooked, offsets apply


def test_edited_variant_uses_edited_sentence_and_predicate():
    env = CounterEnv(succeed_at=9)
    result = run(env, spec(4, 2, edited_last=True), variant="edited")
    assert result.sentences == ["do 0", "do it exactly"]
    assert result.stage_steps == [4, 5] and result.strict_success


def test_unknown_variant_and_chain():
    with pytest.raises(ValueError):
        run(CounterEnv(), spec(1), variant="loose")
    with pytest.raises(KeyError, match="known"):
        tc.get_chain("NoSuchTask")


def test_watch_stages_records_first_step():
    env = CounterEnv()
    state, hook = tc.watch_stages(env, spec(2, 4))
    for step in range(1, 6):
        env.t = step
        hook(step, {}, {})
    assert state["first_done"] == [2, 4]


def test_shipped_chains_build_and_name_their_atomic_tasks():
    from vla.sim.instruction_catalog import load_instruction_templates

    templates = load_instruction_templates()
    for name in tc.CHAINS:
        chain = tc.get_chain(name)
        assert chain.stages
        assert all(stage.atomic_task in templates for stage in chain.stages)


def test_official_sentences_follow_the_atomic_templates():
    from vla.sim.instruction_catalog import match_template_task, load_instruction_templates

    templates = load_instruction_templates()
    langs = {"straw": "straw", "glass_cup": "glass cup", "knife": "knife", "peeler": "peeler",
             "obj1": "ketchup", "obj2": "shaker", "cab_obj1": "ketchup", "cab_obj2": "shaker",
             "bowl1": "bowl", "bowl2": "bowl", "drawer_obj": "spatula"}
    env = SimpleNamespace(get_obj_lang=lambda obj_name: langs[obj_name], drawer_side="left",
                          _CUTTING_MAP={"carrot": "peeler"}, food="carrot")
    env.unwrapped = env
    for name in ("OpenDrawerTakeOut", "StackBowlsCabinet", "CuttingToolSelection",
                 "CategorizeCondiments"):
        chain = tc.get_chain(name)
        for stage, sentence in zip(chain.stages, chain.sentences(env)):
            assert match_template_task(sentence, {stage.atomic_task:
                                                  templates[stage.atomic_task]}), sentence
    assert "peeler" in tc.get_chain("CuttingToolSelection").sentences(env)[0]


@pytest.mark.parametrize("yaw, robot, side", [
    (0.0, (-0.5, -0.1), "right"),            # robot on the drawer's -x side
    (0.0, (0.5, -0.1), "left"),
    (np.pi, (0.5, 0.1), "right"),            # same placement, drawer turned 180 degrees
    (np.pi / 2, (0.1, -0.5), "right"),       # drawer turned 90 degrees
])
def test_drawer_side_follows_manipulate_drawer_convention(yaw, robot, side):
    drawer = SimpleNamespace(pos=np.array([0.0, 0.0, 0.8]), rot=yaw)
    env = SimpleNamespace(drawer=drawer, init_robot_base_pos=[*robot, 0.0])
    env.unwrapped = env
    assert tc.drawer_side_from_robot(env) == side
    assert abs(tc.drawer_lateral_offset(env)) == pytest.approx(0.5)
