"""Stage predicates and sentences for the "open the drawer, then take the object out" chain.

RoboCasa only reports one verdict per env (`_check_success`), and for the
OpenDrawer env that verdict is "the drawer is open". A chain needs one verdict
per stage, so they are written here from simulator state, using the same rules
RoboCasa's own tasks use:

    stage 1 (OpenDrawer)               every drawer joint >= 0.95 open
    stage 2 (PickPlaceDrawerToCounter) object touches a counter AND the gripper
                                       is more than 0.25 m away from it

The object has a different name in each env: `drawer_obj` in OpenDrawer, `obj`
in PickPlaceDrawerToCounter. `stage2_done` takes the name.
"""

from __future__ import annotations

from typing import Any, Dict

OPEN_DRAWER_OBJ = "drawer_obj"  # object name inside the OpenDrawer env
PICKPLACE_OBJ = "obj"  # object name inside the PickPlaceDrawerToCounter env


def drawer_open_fraction(env: Any) -> float:
    """How open the drawer is, 0.0 closed .. 1.0 full range (the smallest joint value)."""
    u = env.unwrapped
    state = u.drawer.get_door_state(env=u)
    return float(min(state.values()))


def stage1_done(env: Any) -> bool:
    """Drawer fully open: same rule as OpenDrawer._check_success."""
    return drawer_open_fraction(env) >= 0.95


def stage2_flags(env: Any, obj_name: str = OPEN_DRAWER_OBJ) -> Dict[str, bool]:
    """The two halves of the stage-2 rule, reported separately for failure analysis."""
    from robocasa.utils import object_utils as OU

    u = env.unwrapped
    try:
        on_counter = bool(OU.check_obj_any_counter_contact(u, obj_name))
        gripper_far = bool(OU.gripper_obj_far(u, obj_name))
    except Exception:  # noqa: BLE001 - a failing predicate means "not done"
        on_counter, gripper_far = False, False
    return {"on_counter": on_counter, "gripper_far": gripper_far}


def stage2_done(env: Any, obj_name: str = OPEN_DRAWER_OBJ) -> bool:
    """Object out of the drawer, resting on a counter, gripper released."""
    flags = stage2_flags(env, obj_name)
    return flags["on_counter"] and flags["gripper_far"]


def stage_sentences(env: Any, stage1: str, obj_name: str = OPEN_DRAWER_OBJ) -> Dict[str, str]:
    """The three sentences: stage 1, stage 2 (official wording) and the compound one."""
    obj = env.unwrapped.get_obj_lang(obj_name=obj_name)
    s2 = f"Pick the {obj} from the drawer and place it on the counter."
    whole = f"{stage1.rstrip('.')}, then {s2[0].lower()}{s2[1:]}"
    return {"stage1": stage1, "stage2": s2, "whole": whole}
