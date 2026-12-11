"""Why does stage 2 fail after a real stage 1?  Two arms, same seeds.

First chain probe (OpenDrawer -> take the object out), 3 seeds, split arm:
stage 1 succeeded 3/3, stage 2 only 1/3, and the two failures had used their
whole remaining budget (490 and 538 of 750 steps). Three explanations fit:

    budget   stage 2 simply ran out of steps (the success took 515 steps)
    state    after stage 1 the drawer is open 100%, but PickPlaceDrawerToCounter
             trains with the drawer ~30% open (Drawer.open_door defaults to
             partial_open=True, which scales the opening by 0.3)
    skill    the frozen policy is just unreliable at stage 2 in this scene

arm `handoff`  OpenDrawer env: stage 1 sentence until the drawer is open, then
               the stage 2 sentence with its OWN full budget (--stage2-steps).
               Removes "budget" as an explanation. Records how open the drawer
               is when stage 2 starts.
arm `native`   PickPlaceDrawerToCounter env: the official task, its own
               instruction, its own scene. Records how open its drawer starts.
               This is stage 2 in the home it was trained in.

Reading the result:
    native high, handoff low   -> the hand-over (scene state) is the problem
    native low, handoff low    -> the policy is weak at stage 2 itself
    handoff high               -> the first probe was only a budget problem

Seeds map to different scenes in the two envs, so compare rates, not seeds.
Failed episodes also record the two halves of the stage-2 rule
(object on counter / gripper far), which says how far the object got.

Usage (project root, GPU box):

    export MUJOCO_GL=egl
    nohup python -u scripts/sim/probe_chain_stage2_diagnosis.py --seeds 0,1,2 > diag.log 2>&1 &
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vla.data.jsonl_io import write_jsonl
from vla.paths import gr00t_ckpt
from vla.sim.drawer_chain import (
    PICKPLACE_OBJ,
    drawer_open_fraction,
    stage1_done,
    stage2_done,
    stage2_flags,
    stage_sentences,
)
from vla.sim.horizons import OFFICIAL_ACTION_STEPS, task_horizon
from vla.sim.observations import read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.rollout import run_rollout


def run_handoff(policy, seed: int, args) -> dict:
    env = make_env("robocasa/OpenDrawer", args.split, seed)
    obs = reset_env(env)
    sent = stage_sentences(env, read_task_instruction(obs, allow_generic_annotation=False))
    r1 = run_rollout(env, policy, obs, sent["stage1"], max_steps=args.stage1_steps,
                     replan_steps=args.replan_steps, success_fn=lambda e, _i: stage1_done(e))
    rec = {"arm": "handoff", "seed": seed, "stage2_sentence": sent["stage2"],
           "stage1_ok": r1.success, "stage1_steps": r1.steps,
           "drawer_open_at_stage2_start": round(drawer_open_fraction(env), 3),
           "stage2_ok": False, "stage2_steps": 0}
    if r1.success:
        r2 = run_rollout(env, policy, r1.obs, sent["stage2"], max_steps=args.stage2_steps,
                         replan_steps=args.replan_steps,
                         success_fn=lambda e, _i: stage2_done(e))
        rec.update(stage2_ok=r2.success, stage2_steps=r2.steps, **stage2_flags(env))
    env.close()
    return rec


def run_native(policy, seed: int, args) -> dict:
    env = make_env("robocasa/PickPlaceDrawerToCounter", args.split, seed)
    obs = reset_env(env)
    sentence = read_task_instruction(obs, allow_generic_annotation=False)
    start_open = round(drawer_open_fraction(env), 3)
    r = run_rollout(env, policy, obs, sentence, max_steps=args.stage2_steps,
                    replan_steps=args.replan_steps,
                    success_fn=lambda e, _i: stage2_done(e, PICKPLACE_OBJ))
    rec = {"arm": "native", "seed": seed, "stage2_sentence": sentence,
           "drawer_open_at_stage2_start": start_open,
           "stage2_ok": r.success, "stage2_steps": r.steps,
           **stage2_flags(env, PICKPLACE_OBJ)}
    env.close()
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="handoff,native")
    ap.add_argument("--stage1-steps", type=int, default=None,
                    help="default: OpenDrawer's official horizon")
    ap.add_argument("--stage2-steps", type=int, default=None,
                    help="default: PickPlaceDrawerToCounter's official horizon")
    ap.add_argument("--replan-steps", type=int, default=OFFICIAL_ACTION_STEPS)
    ap.add_argument("--split", default="target")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--output", default="./outputs/chain_stage2_diagnosis.jsonl")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if args.stage1_steps is None:
        args.stage1_steps = task_horizon("OpenDrawer")
    if args.stage2_steps is None:
        args.stage2_steps = task_horizon("PickPlaceDrawerToCounter")

    import torch
    from vla.system1.gr00t_atomic_policy import Gr00tN15AtomicSystem1

    policy = Gr00tN15AtomicSystem1(model_path=args.model_path or gr00t_ckpt(),
                                   denoising_steps=4, device=args.device)
    runners = {"handoff": run_handoff, "native": run_native}
    records = []
    for s in seeds:
        for arm in args.arms.split(","):
            torch.manual_seed(s)
            rec = runners[arm](policy, s, args)
            print("[result] " + json.dumps(rec, ensure_ascii=False), flush=True)
            records.append(rec)
            write_jsonl(Path(args.output), [rec], append=True)
    for arm in args.arms.split(","):
        rs = [r for r in records if r["arm"] == arm]
        print(f"[summary] {arm}: stage2 {sum(r['stage2_ok'] for r in rs)}/{len(rs)}", flush=True)


if __name__ == "__main__":
    main()
