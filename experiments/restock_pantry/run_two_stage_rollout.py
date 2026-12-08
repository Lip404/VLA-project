"""Two-stage closed loop on RestockPantry: one single-clause instruction per can.

Experiment, not part of the pipeline. Kept as the reference implementation of a
stage detector; the scene it targets is out of distribution for the frozen
checkpoint (see docs/system1_limitations.md), so it does not succeed.

Why this scene. RestockPantry puts an already-open cabinet and two graspable
canned-food objects on the counter. Its `_check_success` is

    obj1_inside_cab and obj2_inside_cab and cans_close and gripper_obj_far

so the environment reports only a single all-or-nothing verdict and never says
"the first can is done". That missing mid-signal is exactly what the stage
detector below supplies.

What this measures. The shipped instruction for this scene is plural -- "pick the
cans ... place them ..." -- and every plural or compound instruction tried so far
scored 0. Here the loop splits it into one clause per can and switches clauses at
the moment the first can actually lands in the cabinet. If the split version
succeeds where the plural one fails, that is the layering argument in one number.

Usage (from the project root):

    export MUJOCO_GL=egl
    python -u experiments/restock_pantry/run_two_stage_rollout.py --seed 0
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from robocasa.utils import object_utils as OU

from vla.data.jsonl_io import write_jsonl
from vla.paths import gr00t_ckpt
from vla.sim.observations import LANGUAGE_KEY
from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.rollout import run_rollout
from vla.system1.gr00t_atomic_policy import Gr00tN15AtomicSystem1

# One clause per can. Deliberately identical wording for both stages: after the
# first can leaves the counter only one canned-food object remains in view, so
# the policy should target whatever is still there without needing a spatial
# qualifier. If both stages end up chasing the same can, that tells us the
# wording has to carry the distinction and this constant must change.
STAGE_INSTRUCTION = "Pick the can from the counter and place it in the cabinet."


def in_cab(env, name: str) -> bool:
    try:
        return bool(OU.obj_inside_of(env.unwrapped, name, env.unwrapped.cab))
    except Exception:  # noqa: BLE001
        return False


def run(args: argparse.Namespace) -> dict:
    env = make_env("RestockPantry", args.split, args.seed)
    obs = reset_env(env)

    shipped = obs.get(LANGUAGE_KEY)
    print(f"[shipped instruction] {shipped!r}", flush=True)
    print(f"[split instruction]  {STAGE_INSTRUCTION!r} x2", flush=True)
    print(f"[initial] obj1_in_cab={in_cab(env, 'obj1')} obj2_in_cab={in_cab(env, 'obj2')}", flush=True)

    policy = Gr00tN15AtomicSystem1(
        model_path=gr00t_ckpt(),
        denoising_steps=4,
        device=args.device,
    )
    print("[policy] ready", flush=True)

    state: Dict[str, Any] = {"stage": 1, "stage1_step": None, "stage2_step": None}

    def detect_stage(step: int, _obs) -> bool:
        """Stage detector. Returns True when the stage switched, to drop queued actions."""
        switched = False
        if state["stage"] == 1 and in_cab(env, "obj1"):
            state["stage1_step"] = step
            state["stage"] = 2
            switched = True
            print(f"[stage] first can in cabinet at step {step}, switching clause", flush=True)
        if state["stage"] == 2 and in_cab(env, "obj2"):
            state["stage2_step"] = step
            print(f"[stage] second can in cabinet at step {step}", flush=True)
        return switched

    def log_progress(step: int, _obs, _info) -> None:
        if step % 50 == 0:
            print(
                f"[step {step}] stage={state['stage']} "
                f"obj1_in_cab={in_cab(env, 'obj1')} obj2_in_cab={in_cab(env, 'obj2')}",
                flush=True,
            )

    rollout = run_rollout(
        env, policy, obs, STAGE_INSTRUCTION,
        max_steps=args.max_steps, replan_steps=args.replan_steps,
        before_step=detect_stage, after_step=log_progress,
    )
    env.close()

    record = {
        "env": "robocasa/RestockPantry",
        "mode": "two_stage",
        "seed": args.seed,
        "shipped_instruction": shipped,
        "stage_instruction": STAGE_INSTRUCTION,
        "steps_run": rollout.steps,
        "outcome": rollout.outcome,
        "stage1_done_step": state["stage1_step"],
        "stage2_done_step": state["stage2_step"],
    }
    print("[result] " + json.dumps(record, ensure_ascii=False), flush=True)

    write_jsonl(args.output, [record], append=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=900)
    parser.add_argument("--split", default="target")
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="./outputs/restock_two_stage.jsonl")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
