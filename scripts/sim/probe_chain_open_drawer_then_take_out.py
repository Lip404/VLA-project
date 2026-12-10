"""Can the frozen System 1 chain two atomic skills in one scene?

Pair under test (both are in the 18 atomic_seen tasks):

    stage 1  OpenDrawer              "Open the left drawer."
    stage 2  PickPlaceDrawerToCounter "Pick the <obj> from the drawer and place it on the counter."

Why this pair. The OpenDrawer scene already hides a graspable tool/utensil
(`drawer_obj`) inside the drawer, so after stage 1 the drawer is open and the
object is reachable: stage 2 cannot start before stage 1 is done. That ordering
is what makes it a real sub-task chain and not two independent jobs.

The env's own `_check_success` is only OpenDrawer's verdict, so each stage gets
its own predicate, written from the simulator state (same helpers RoboCasa uses):

    stage 1 done: every joint of the drawer >= 0.95 open   (OpenDrawer's rule)
    stage 2 done: drawer_obj touches a counter AND gripper is > 0.25 m away
                  (PickPlaceDrawerToCounter's rule, with the object's real name)

Two arms, same seed, same scene, same torch seed:

    split  stage 1 sentence until stage 1 is done (<= --stage1-steps), then the
           stage 2 sentence for the rest of the --total-steps budget.
    whole  one compound sentence for the whole --total-steps budget; stage
           predicates are only observed, never used to switch.

Usage (project root, GPU box):

    export MUJOCO_GL=egl
    python -u scripts/sim/probe_chain_open_drawer_then_take_out.py --seeds 0,1,2
    python -u scripts/sim/probe_chain_open_drawer_then_take_out.py --seeds 0,1,2 --no-policy   # simulator only, no GPU weights
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from vla.data.jsonl_io import write_jsonl
from vla.paths import gr00t_ckpt
from vla.sim.observations import read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.rollout import run_rollout

ENV_NAME = "robocasa/OpenDrawer"
OBJ = "drawer_obj"


# ------------------------------------------------------------ stage predicates
def stage1_done(env) -> bool:
    """Drawer fully open: same rule as OpenDrawer._check_success."""
    u = env.unwrapped
    state = u.drawer.get_door_state(env=u)
    return all(v >= 0.95 for v in state.values())


def stage2_done(env) -> bool:
    """Object out of the drawer, resting on a counter, gripper released."""
    from robocasa.utils import object_utils as OU

    u = env.unwrapped
    try:
        return bool(OU.check_obj_any_counter_contact(u, OBJ) and OU.gripper_obj_far(u, OBJ))
    except Exception:  # noqa: BLE001 - a failing predicate means "not done"
        return False


def stage_sentences(env, stage1: str) -> Dict[str, str]:
    u = env.unwrapped
    obj = u.get_obj_lang(obj_name=OBJ)
    s2 = f"Pick the {obj} from the drawer and place it on the counter."
    whole = f"{stage1.rstrip('.')}, then {s2[0].lower()}{s2[1:]}"
    return {"stage1": stage1, "stage2": s2, "whole": whole}


# ------------------------------------------------------------ simulator-only check
def check_scene(seed: int, split: str) -> dict:
    env = make_env(ENV_NAME, split, seed)
    obs = reset_env(env)
    s1 = read_task_instruction(obs, allow_generic_annotation=False)
    sent = stage_sentences(env, s1)
    rec = {"seed": seed, **sent,
           "initial_stage1": stage1_done(env), "initial_stage2": stage2_done(env)}
    # Sanity: force the drawer open and check that the stage-1 predicate flips.
    try:
        u = env.unwrapped
        u.drawer.open_door(env=u, min=1.0, max=1.0)
        u.sim.forward()
        rec["after_forced_open_stage1"] = stage1_done(env)
    except Exception as exc:  # noqa: BLE001
        rec["after_forced_open_stage1"] = f"error: {exc!r}"
    env.close()
    print("[scene] " + json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


# ------------------------------------------------------------ the two arms
def run_split(policy, seed: int, args) -> dict:
    env = make_env(ENV_NAME, args.split, seed)
    obs = reset_env(env)
    sent = stage_sentences(env, read_task_instruction(obs, allow_generic_annotation=False))
    r1 = run_rollout(env, policy, obs, sent["stage1"], max_steps=args.stage1_steps,
                     replan_steps=args.replan_steps, success_fn=lambda e, _i: stage1_done(e))
    s1_ok = r1.success
    s2_ok, s2_steps = False, 0
    if s1_ok:
        r2 = run_rollout(env, policy, r1.obs, sent["stage2"],
                         max_steps=args.total_steps - r1.steps,
                         replan_steps=args.replan_steps, success_fn=lambda e, _i: stage2_done(e))
        s2_ok, s2_steps = r2.success, r2.steps
    env.close()
    return {"arm": "split", "seed": seed, **sent, "stage1_ok": s1_ok, "stage1_steps": r1.steps,
            "stage2_ok": s2_ok, "stage2_steps": s2_steps, "chain_ok": s1_ok and s2_ok}


def run_whole(policy, seed: int, args) -> dict:
    env = make_env(ENV_NAME, args.split, seed)
    obs = reset_env(env)
    sent = stage_sentences(env, read_task_instruction(obs, allow_generic_annotation=False))
    seen: Dict[str, Any] = {"stage1_step": None}

    def watch(step, _obs, _info) -> None:
        if seen["stage1_step"] is None and stage1_done(env):
            seen["stage1_step"] = step

    r = run_rollout(env, policy, obs, sent["whole"], max_steps=args.total_steps,
                    replan_steps=args.replan_steps, success_fn=lambda e, _i: stage2_done(e),
                    after_step=watch)
    env.close()
    return {"arm": "whole", "seed": seed, **sent, "stage1_ok": seen["stage1_step"] is not None,
            "stage1_steps": seen["stage1_step"], "stage2_ok": r.success, "stage2_steps": r.steps,
            "chain_ok": r.success}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="split,whole")
    ap.add_argument("--stage1-steps", type=int, default=300)
    ap.add_argument("--total-steps", type=int, default=750)
    ap.add_argument("--replan-steps", type=int, default=5)
    ap.add_argument("--split", default="target")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--no-policy", action="store_true", help="only check scenes and predicates")
    ap.add_argument("--output", default="./outputs/chain_open_drawer_take_out.jsonl")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.no_policy:
        for s in seeds:
            check_scene(s, args.split)
        return

    import torch
    from vla.system1.gr00t_atomic_policy import Gr00tN15AtomicSystem1

    policy = Gr00tN15AtomicSystem1(model_path=args.model_path or gr00t_ckpt(),
                                   denoising_steps=4, device=args.device)
    runners = {"split": run_split, "whole": run_whole}
    records = []
    for s in seeds:
        for arm in args.arms.split(","):
            torch.manual_seed(s)  # same sampling noise start for both arms
            rec = runners[arm](policy, s, args)
            print("[result] " + json.dumps(rec, ensure_ascii=False), flush=True)
            records.append(rec)
            write_jsonl(Path(args.output), [rec], append=True)
    for arm in args.arms.split(","):
        rs = [r for r in records if r["arm"] == arm]
        print(f"[summary] {arm}: stage1 {sum(r['stage1_ok'] for r in rs)}/{len(rs)}, "
              f"chain {sum(r['chain_ok'] for r in rs)}/{len(rs)}", flush=True)


if __name__ == "__main__":
    main()
