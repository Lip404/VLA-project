"""Two-stage closed loop on RestockPantry: feed one single-clause instruction per
can instead of the shipped plural sentence.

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

Usage (card, inside venv, from the project root):

    export MUJOCO_GL=egl
    python -u scripts/sim/sim_restock_two_stage.py --seed 0
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym
import numpy as np
import robocasa  # noqa: F401

from robocasa.utils import object_utils as OU
from robocasa.utils.env_utils import convert_action

from scripts.sim.system1_gr00t_n15_atomic import Gr00tN15AtomicSystem1

CHECKPOINT = (
    "/root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/"
    "target_posttraining/atomic_seen/checkpoint-60000"
)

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
    env = gym.make("robocasa/RestockPantry", split=args.split, seed=args.seed)
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result

    shipped = obs.get("annotation.human.task_description")
    print(f"[shipped instruction] {shipped!r}", flush=True)
    print(f"[split instruction]  {STAGE_INSTRUCTION!r} x2", flush=True)
    print(f"[initial] obj1_in_cab={in_cab(env, 'obj1')} obj2_in_cab={in_cab(env, 'obj2')}", flush=True)

    policy = Gr00tN15AtomicSystem1(
        model_path=CHECKPOINT,
        denoising_steps=4,
        device=args.device,
        replan_steps=args.replan_steps,
    )
    print("[policy] ready", flush=True)

    plan: collections.deque = collections.deque()
    stage = 1
    steps = 0
    stage1_step = None
    stage2_step = None
    outcome = "max_steps"

    for step in range(1, args.max_steps + 1):
        if stage == 1 and in_cab(env, "obj1"):
            stage1_step = step
            stage = 2
            plan.clear()
            print(f"[stage] first can in cabinet at step {step}, switching clause", flush=True)
        if stage == 2 and in_cab(env, "obj2"):
            stage2_step = step
            print(f"[stage] second can in cabinet at step {step}", flush=True)

        if not plan:
            chunk = policy.act(obs, STAGE_INSTRUCTION)
            for t in range(min(args.replan_steps, chunk.shape[0])):
                plan.append(chunk[t])

        obs, _reward, terminated, truncated, _info = env.step(
            convert_action(plan.popleft())
        )
        steps = step

        try:
            solved = bool(np.asarray(env.unwrapped._check_success()).any())
        except Exception:  # noqa: BLE001
            solved = False

        if solved:
            outcome = "success"
            break
        if terminated or truncated:
            outcome = "terminated"
            break

        if step % 50 == 0:
            print(
                f"[step {step}] stage={stage} "
                f"obj1_in_cab={in_cab(env, 'obj1')} obj2_in_cab={in_cab(env, 'obj2')}",
                flush=True,
            )

    env.close()
    record = {
        "env": "robocasa/RestockPantry",
        "mode": "two_stage",
        "seed": args.seed,
        "shipped_instruction": shipped,
        "stage_instruction": STAGE_INSTRUCTION,
        "steps_run": steps,
        "outcome": outcome,
        "stage1_done_step": stage1_step,
        "stage2_done_step": stage2_step,
    }
    print("[result] " + json.dumps(record, ensure_ascii=False), flush=True)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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