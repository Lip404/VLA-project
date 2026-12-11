"""Probe which atomic skills the frozen GR00T N1.5 checkpoint actually has.

The composite task SetupFrying never moved its pan in 1200 steps. The subtask
labeller's own source says the pan's cabinet -> stove move has no counterpart
in the task bank (`No bank name covers cabinet -> stove, so it is a declared
extension`), and `robocasa/PickPlaceCabinetToStove` is indeed absent from
gym.registry, while `robocasa/PickPlaceCounterToStove` is present.

So the question worth asking is no longer "can the composite work" but "which
atomic skills does this checkpoint actually have". This script answers that for
any registered env, one env name at a time, without editing code between runs.

Usage (from the project root):

    export MUJOCO_GL=egl
    python -u scripts/sim/probe_atomic_task.py --env robocasa/PickPlaceCounterToStove --seeds 0,1,2
    python -u scripts/sim/probe_atomic_task.py --env robocasa/TurnOnStove --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vla.data.jsonl_io import write_jsonl
from vla.paths import gr00t_ckpt
from vla.sim.horizons import OFFICIAL_ACTION_STEPS, resolve_max_steps
from vla.sim.observations import read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.rollout import run_rollout
from vla.system1.gr00t_atomic_policy import Gr00tN15AtomicSystem1


def run_one(args: argparse.Namespace, policy: Gr00tN15AtomicSystem1, seed: int) -> dict:
    max_steps = resolve_max_steps(args.env, args.max_steps)
    env = make_env(args.env, args.split, seed)
    obs = reset_env(env)

    instruction = read_task_instruction(obs, allow_generic_annotation=False)
    if instruction is None:
        raise KeyError("no task description in the observation")
    print(f"[seed {seed}] instruction={instruction!r}", flush=True)

    def report_halfway(step, _obs, _info) -> None:
        if step == max_steps // 2:
            print(f"[seed {seed}] halfway, not yet solved", flush=True)

    rollout = run_rollout(
        env, policy, obs, instruction,
        max_steps=max_steps, replan_steps=args.replan_steps,
        after_step=report_halfway,
    )
    env.close()

    record = {
        "env": args.env,
        "seed": seed,
        "instruction": instruction,
        "step_budget": max_steps,
        "replan_steps": args.replan_steps,
        "steps_run": rollout.steps,
        "outcome": rollout.outcome,
        "success": rollout.success,
    }
    print("[result] " + json.dumps(record, ensure_ascii=False), flush=True)
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env", required=True)
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="step budget; default is the task's official horizon")
    parser.add_argument("--split", default="target")
    parser.add_argument("--replan-steps", type=int, default=OFFICIAL_ACTION_STEPS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model-path",
        default=None,
        help="checkpoint dir; defaults to $GR00T_CKPT or the auto-detected layout",
    )
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    # The policy loads once for all seeds; only the simulator is rebuilt per seed.
    policy = Gr00tN15AtomicSystem1(
        model_path=args.model_path or gr00t_ckpt(),
        denoising_steps=4,
        device=args.device,
    )
    records = [run_one(args, policy, s) for s in seeds]

    hits = sum(1 for r in records if r["success"])
    print(f"[summary] {args.env} success {hits}/{len(records)}", flush=True)

    out = Path(args.output or f"./outputs/probe_{args.env.split('/')[-1]}.jsonl")
    write_jsonl(out, records, append=True)
    print(f"[trace] appended to {out}", flush=True)


if __name__ == "__main__":
    main()
