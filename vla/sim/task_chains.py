"""Oracle sub-task chains: composite tasks written as sequences of atomic tasks.

A chain is the "human gives the correct sub-tasks" condition (A3 / C3 in the
research plan). Each stage names the atomic task it stands for, the official
sentence for it (filled from the atomic template, so System 1 sees exactly
its training wording), and a stage predicate written from simulator state with
robocasa's own helpers. Stages switch when the predicate holds: that is oracle
switching, fine for analysis, not allowed in a leaderboard submission.

Two sentence variants per stage:

    official  the atomic template verbatim. The last stage of a composite often
              cannot say where the object really goes ("on the counter" instead
              of "in the glass cup"), so the composite's own success check can
              fail even when every stage succeeds.
    edited    the same template with the destination rewritten to the composite
              goal. Off the training wording, so it measures how much the policy
              follows a destination it was not trained on.

Every run reports both the relaxed result (all stage predicates held) and the
strict one (the composite env's own `_check_success`). Their gap is the
"destination cannot be expressed" cost.

Scope: the four target composites fully covered by the 18-task atomic
checkpoint, plus the OpenDrawer -> take-out probe. The other eleven composites
decomposable into the 65 atomic tasks are added once a 65-task checkpoint is
chosen. NavigateKitchen legs inside a pick-and-place (DeliverStraw) are not
separate stages: an atomic pick-and-place sentence cannot be split around them.

Simulator behaviour of these specs is untested off the GPU box. Run
`scripts/sim/check_task_chains.py` (no policy, no GPU weights) before using one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from vla.sim.drawer_chain import drawer_open_fraction
from vla.sim.rollout import run_rollout
from vla.sim.success import check_env_success

EnvFn = Callable[[Any], Any]
DRAWER_OPEN_THRESHOLD = 0.95  # OpenDrawer's own success rule

PICK_DRAWER_TO_COUNTER = "Pick the {obj_lang} from the drawer and place it on the counter."
PICK_COUNTER_TO_CABINET = "Pick the {obj_lang} from the counter and place it in the cabinet."
OPEN_DRAWER = "Open the {side} drawer."


# ------------------------------------------------------------ predicates
def _u(env: Any) -> Any:
    return getattr(env, "unwrapped", env)


def _safe(fn: Callable[[], Any]) -> bool:
    try:
        return bool(np.asarray(fn()).any())
    except Exception:  # noqa: BLE001 - a failing predicate means "not done"
        return False


def fixture_open(attr: str, threshold: float = DRAWER_OPEN_THRESHOLD) -> EnvFn:
    """Every joint of fixture `env.<attr>` at least `threshold` open."""
    def done(env: Any) -> bool:
        u = _u(env)
        return _safe(lambda: min(getattr(u, attr).get_door_state(env=u).values()) >= threshold)
    return done


def obj_on_counter_released(obj: str) -> EnvFn:
    """Object touches any counter and the gripper is > 0.25 m away."""
    def done(env: Any) -> bool:
        from robocasa.utils import object_utils as OU

        u = _u(env)
        return _safe(lambda: OU.check_obj_any_counter_contact(u, obj)) and \
            _safe(lambda: OU.gripper_obj_far(u, obj))
    return done


def obj_inside_fixture_released(obj: str, fixture_attr: str) -> EnvFn:
    """Object inside fixture `env.<fixture_attr>` and the gripper is > 0.25 m away."""
    def done(env: Any) -> bool:
        from robocasa.utils import object_utils as OU

        u = _u(env)
        return _safe(lambda: OU.obj_inside_of(u, obj, getattr(u, fixture_attr))) and \
            _safe(lambda: OU.gripper_obj_far(u, obj))
    return done


def env_success(env: Any) -> bool:
    """The composite env's own verdict."""
    return check_env_success(env)


# ------------------------------------------------------------ sentence helpers
def obj_lang(env: Any, obj: str) -> str:
    return _u(env).get_obj_lang(obj_name=obj)


def drawer_lateral_offset(env: Any, fixture_attr: str = "drawer") -> float:
    """Robot spawn position along the drawer's own x axis, in metres.

    ManipulateDrawer places the robot at offset (-x, -0.10) or (+x, -0.10) in
    the frame of the counter holding the drawer and calls the drawer "right"
    in the first case and "left" in the second. This reads the same quantity
    back: the robot's spawn position (`init_robot_base_pos`) minus the drawer
    position, rotated into the drawer's yaw frame. Near zero means the robot
    stands in front of the drawer and "left"/"right" is ill defined.
    """
    u = _u(env)
    fixture = getattr(u, fixture_attr)
    robot = np.asarray(getattr(u, "init_robot_base_pos"), dtype=float)[:2]
    delta = robot - np.asarray(fixture.pos, dtype=float)[:2]
    yaw = float(fixture.rot)
    # rotate the world-frame offset by -yaw into the fixture frame
    return float(np.cos(yaw) * delta[0] + np.sin(yaw) * delta[1])


def drawer_side_from_robot(env: Any, fixture_attr: str = "drawer") -> str:
    """'left' or 'right' in ManipulateDrawer's convention (see drawer_lateral_offset).

    A robot on the drawer's negative-x side sees the drawer on its right.
    Composite envs do not store the word, so it is recomputed; checked against
    OpenDrawer's own `drawer_side` by `scripts/sim/check_task_chains.py --check-side`.
    """
    return "right" if drawer_lateral_offset(env, fixture_attr) < 0 else "left"


# ------------------------------------------------------------ specs
@dataclass
class Stage:
    """One atomic step of a chain."""

    atomic_task: str
    official: EnvFn            # env -> sentence in the atomic template's wording
    done: EnvFn                # env -> bool, the stage predicate
    edited: Optional[EnvFn] = None   # env -> sentence with the composite destination
    edited_done: Optional[EnvFn] = None  # predicate matching the edited sentence


@dataclass
class ChainSpec:
    name: str
    env_name: str
    stages: List[Stage]
    fixtures: Tuple[str, ...] = ()
    notes: str = ""
    extra: Optional[Callable[[Any], Dict[str, Any]]] = None  # task-specific record fields
    # Tasks whose official horizons add up to the chain's budget. Empty means the
    # env's own horizon (right for composites; an atomic-scene probe needs the sum).
    budget_tasks: Tuple[str, ...] = ()

    def sentences(self, env: Any, variant: str = "official") -> List[str]:
        out = []
        for stage in self.stages:
            fn = stage.edited if variant == "edited" and stage.edited else stage.official
            out.append(fn(env))
        return out


def _open_drawer_take_out() -> ChainSpec:
    return ChainSpec(
        name="OpenDrawerTakeOut",
        env_name="OpenDrawer",
        stages=[
            Stage("OpenDrawer",
                  official=lambda e: OPEN_DRAWER.format(side=_u(e).drawer_side),
                  done=lambda e: drawer_open_fraction(e) >= DRAWER_OPEN_THRESHOLD),
            Stage("PickPlaceDrawerToCounter",
                  official=lambda e: PICK_DRAWER_TO_COUNTER.format(
                      obj_lang=obj_lang(e, "drawer_obj")),
                  done=obj_on_counter_released("drawer_obj")),
        ],
        fixtures=("drawer",),
        notes="Probe chain inside the OpenDrawer scene; the env's own check is stage 1 only.",
        budget_tasks=("OpenDrawer", "PickPlaceDrawerToCounter"),
    )


def _deliver_straw() -> ChainSpec:
    return ChainSpec(
        name="DeliverStraw",
        env_name="DeliverStraw",
        stages=[
            Stage("OpenDrawer",
                  official=lambda e: OPEN_DRAWER.format(side=drawer_side_from_robot(e)),
                  done=fixture_open("drawer")),
            Stage("PickPlaceDrawerToCounter",
                  official=lambda e: PICK_DRAWER_TO_COUNTER.format(obj_lang=obj_lang(e, "straw")),
                  done=obj_on_counter_released("straw"),
                  edited=lambda e: (f"Pick the {obj_lang(e, 'straw')} from the drawer and place "
                                    f"it inside the {obj_lang(e, 'glass_cup')} on the dining "
                                    "counter."),
                  edited_done=env_success),
        ],
        fixtures=("drawer",),
        extra=lambda e: {"drawer_side": drawer_side_from_robot(e),
                         "drawer_lateral_offset": round(drawer_lateral_offset(e), 3)},
        notes="Labeler order: OpenDrawer, pick, NavigateKitchen, place. The drive is "
              "inside stage 2. The robot spawns roughly in front of the drawer (robocasa's "
              "labeler says 'the drawer in front of the robot'), so the left/right word "
              "can be ill defined; drawer_lateral_offset is recorded for that reason.",
    )


def _stack_bowls_cabinet() -> ChainSpec:
    # bowl2 is scaled 0.95 and bowl1 0.7: the larger one goes in first.
    return ChainSpec(
        name="StackBowlsCabinet",
        env_name="StackBowlsCabinet",
        stages=[
            Stage("PickPlaceCounterToCabinet",
                  official=lambda e: PICK_COUNTER_TO_CABINET.format(obj_lang=obj_lang(e, "bowl2")),
                  done=obj_inside_fixture_released("bowl2", "cabinet")),
            Stage("PickPlaceCounterToCabinet",
                  official=lambda e: PICK_COUNTER_TO_CABINET.format(obj_lang=obj_lang(e, "bowl1")),
                  done=obj_inside_fixture_released("bowl1", "cabinet"),
                  edited=lambda e: (f"Pick the {obj_lang(e, 'bowl1')} from the counter and "
                                    f"place it in the {obj_lang(e, 'bowl2')} in the cabinet."),
                  edited_done=env_success),
        ],
        fixtures=("cabinet",),
        notes="Both bowls are usually called 'bowl', so the two official sentences can be "
              "identical: the policy must pick the right bowl from the image alone.",
    )


def _cutting_tool_selection() -> ChainSpec:
    def tool(env: Any) -> str:
        u = _u(env)
        return u._CUTTING_MAP[u.food]

    def tools_out(env: Any) -> Dict[str, Any]:
        """Which tools left the drawer: the language-following measurement."""
        return {
            "food": _u(env).food,
            "correct_tool": tool(env),
            "knife_on_counter": obj_on_counter_released("knife")(env),
            "peeler_on_counter": obj_on_counter_released("peeler")(env),
        }

    return ChainSpec(
        name="CuttingToolSelection",
        env_name="CuttingToolSelection",
        stages=[
            Stage("PickPlaceDrawerToCounter",
                  official=lambda e: PICK_DRAWER_TO_COUNTER.format(
                      obj_lang=obj_lang(e, tool(e))),
                  done=lambda e: obj_on_counter_released(tool(e))(e),
                  edited=lambda e: (f"Pick the {obj_lang(e, tool(e))} from the drawer and "
                                    "place it on the cutting board."),
                  edited_done=env_success),
        ],
        fixtures=("drawer",),
        extra=tools_out,
        notes="The oracle supplies the food->tool mapping (_CUTTING_MAP); that mapping is "
              "the planning part System 2 must get right.",
    )


def _categorize_condiments() -> ChainSpec:
    def edited(obj: str, ref: str) -> EnvFn:
        return lambda e: (f"Pick the {obj_lang(e, obj)} from the counter and place it in the "
                          f"cabinet next to the {obj_lang(e, ref)}.")

    return ChainSpec(
        name="CategorizeCondiments",
        env_name="CategorizeCondiments",
        stages=[
            Stage("PickPlaceCounterToCabinet",
                  official=lambda e: PICK_COUNTER_TO_CABINET.format(obj_lang=obj_lang(e, "obj1")),
                  done=obj_inside_fixture_released("obj1", "cab"),
                  edited=edited("obj1", "cab_obj1")),
            Stage("PickPlaceCounterToCabinet",
                  official=lambda e: PICK_COUNTER_TO_CABINET.format(obj_lang=obj_lang(e, "obj2")),
                  done=obj_inside_fixture_released("obj2", "cab"),
                  edited=edited("obj2", "cab_obj2"),
                  edited_done=env_success),
        ],
        fixtures=("cab",),
        notes="Strict success also needs each item within 15 cm of its counterpart.",
    )


CHAINS: Dict[str, Callable[[], ChainSpec]] = {
    "OpenDrawerTakeOut": _open_drawer_take_out,
    "DeliverStraw": _deliver_straw,
    "StackBowlsCabinet": _stack_bowls_cabinet,
    "CuttingToolSelection": _cutting_tool_selection,
    "CategorizeCondiments": _categorize_condiments,
}


def get_chain(name: str) -> ChainSpec:
    if name not in CHAINS:
        raise KeyError(f"unknown chain {name!r}; known: {sorted(CHAINS)}")
    return CHAINS[name]()


# ------------------------------------------------------------ running
@dataclass
class ChainResult:
    variant: str
    sentences: List[str]
    stage_ok: List[bool]
    stage_steps: List[int]
    steps: int
    relaxed_success: bool
    strict_success: bool
    obs: Dict[str, Any] = field(default_factory=dict)

    def record(self) -> Dict[str, Any]:
        return {
            "variant": self.variant,
            "sentences": self.sentences,
            "stage_ok": self.stage_ok,
            "stage_steps": self.stage_steps,
            "stages_completed": int(sum(self.stage_ok)),
            "steps": self.steps,
            "relaxed_success": self.relaxed_success,
            "strict_success": self.strict_success,
        }


def run_chain(
    env: Any,
    policy: Any,
    obs: Dict[str, Any],
    spec: ChainSpec,
    *,
    budget: int,
    replan_steps: int,
    variant: str = "official",
    after_step: Optional[Callable[[int, Dict[str, Any], Dict[str, Any]], None]] = None,
    before_stage: Optional[Callable[[int, Any], None]] = None,
) -> ChainResult:
    """Run the stages in order with oracle switching, sharing one step budget.

    A stage ends when its predicate holds (switch) or the remaining budget is
    spent (the chain stops there). `before_stage(index, env)` runs just before
    each stage starts; state interventions (reset the arm, set the drawer) hook
    in here. Step numbers seen by `after_step` count from the chain start.
    """
    if variant not in ("official", "edited"):
        raise ValueError("variant must be 'official' or 'edited'")
    sentences = spec.sentences(env, variant)
    stage_ok: List[bool] = []
    stage_steps: List[int] = []
    used = 0
    for i, (stage, sentence) in enumerate(zip(spec.stages, sentences)):
        if used >= budget:
            break
        if before_stage is not None:
            before_stage(i, env)
        use_edited = variant == "edited" and stage.edited is not None
        done = stage.edited_done if use_edited and stage.edited_done else stage.done
        offset = used

        def shifted(step, o, info, _off=offset):
            if after_step is not None:
                after_step(step + _off, o, info)

        r = run_rollout(env, policy, obs, sentence, max_steps=budget - used,
                        replan_steps=replan_steps, success_fn=lambda e, _i, d=done: d(e),
                        after_step=shifted if after_step is not None else None)
        obs = r.obs
        used += r.steps
        stage_ok.append(r.success)
        stage_steps.append(r.steps)
        if not r.success:
            break
    relaxed = len(stage_ok) == len(spec.stages) and all(stage_ok)
    return ChainResult(variant, sentences, stage_ok, stage_steps, used, relaxed,
                       check_env_success(env), obs)


def watch_stages(env: Any, spec: ChainSpec) -> Tuple[Dict[str, Any], Callable]:
    """For whole-instruction runs: record the first step each stage predicate held.

    Returns (state, after_step hook). Predicates are only observed; nothing
    switches. state["first_done"][i] is None until stage i's predicate holds.
    """
    state: Dict[str, Any] = {"first_done": [None] * len(spec.stages)}

    def hook(step: int, _obs: Dict[str, Any], _info: Dict[str, Any]) -> None:
        for i, stage in enumerate(spec.stages):
            if state["first_done"][i] is None and stage.done(env):
                state["first_done"][i] = step

    return state, hook
