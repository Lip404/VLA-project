"""Generic atomic-task probe for the GR00T N1.5 checkpoint.

The composite task SetupFrying never moved its pan in 1200 steps. The subtask
labeller's own source says the pan's cabinet -> stove move has no counterpart
in the task bank (`No bank name covers cabinet -> stove, so it is a declared
extension`), and `robocasa/PickPlaceCabinetToStove` is indeed absent from
gym.registry, while `robocasa/PickPlaceCounterToStove` is present.

So the question worth asking is no longer "can the composite work" but "which
atomic skills does this checkpoint actually have". This script answers that for
any registered env, one env name at a time, without editing code between runs.

Usage (card, inside venv, from the project root):

    export MUJOCO_GL=egl
    python -u scripts/sim/sim_atomic_probe.py --env robocasa/PickPlaceCounterToStove --seeds 0,1,2
    python -u scripts/sim/sim_atomic_probe.py --env robocasa/TurnOnStove --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym
import numpy as np
import robocasa  # noqa: F401

from robocasa.utils.env_utils import convert_action

from scripts.paths import gr00t_ckpt
from scripts.sim.system1_gr00t_n15_atomic import Gr00tN15AtomicSystem1

# Two layouts are in circulation (matpool nested, colab flattened). scripts/paths
# detects which one is present; GR00T_CKPT still wins if you need to point
# somewhere unusual.
CHECKPOINT = os.environ.get("GR00T_CKPT") or gr00t_ckpt()


def run_one(args: argparse.Namespace, seed: int) -> dict:
    env = gym.make(args.env, split=args.split, seed=seed)
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result

    instruction = obs["annotation.human.task_description"]
    print(f"[seed {seed}] instruction={instruction!r}", flush=True)

    policy = Gr00tN15AtomicSystem1(
        model_path=args.model_path or CHECKPOINT,
        denoising_steps=4,
        device=args.device,
        replan_steps=args.replan_steps,
    )

    plan: collections.deque = collections.deque()
    steps = 0
    success = False
    outcome = "max_steps"
    touch = False

    for step in range(1, args.max_steps + 1):
        if not plan:
            chunk = policy.act(obs, instruction)
            for t in range(min(args.replan_steps, chunk.shape[0])):
                plan.append(chunk[t])

        obs, _reward, terminated, truncated, _info = env.step(
            convert_action(plan.popleft())
        )
        steps = step

        try:
            success = bool(np.asarray(env.unwrapped._check_success()).any())
        except Exception:  # noqa: BLE001
            success = False

        if success:
            outcome = "success"
            break
        if terminated or truncated:
            outcome = "terminated"
            break

        if step == args.max_steps // 2 and not touch:
            print(f"[seed {seed}] halfway, not yet solved", flush=True)
            touch = True

    env.close()
    record = {
        "env": args.env,
        "seed": seed,
        "instruction": instruction,
        "steps_run": steps,
        "outcome": outcome,
        "success": success,
    }
    print("[result] " + json.dumps(record, ensure_ascii=False), flush=True)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--split", default="target")
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model-path",
        default=None,
        help=f"checkpoint dir; defaults to $GR00T_CKPT or {CHECKPOINT}",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    records = [run_one(args, s) for s in seeds]

    hits = sum(1 for r in records if r["success"])
    print(f"[summary] {args.env} success {hits}/{len(records)}", flush=True)

    out = Path(args.output or f"./outputs/probe_{args.env.split('/')[-1]}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[trace] appended to {out}", flush=True)


if __name__ == "__main__":
    main()