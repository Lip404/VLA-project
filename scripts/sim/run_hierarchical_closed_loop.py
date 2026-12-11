"""run_hierarchical_closed_loop.py

Hierarchical closed loop on the real simulator: System2 (Qwen2-VL + subtask
LoRA) reads one frame and plans, the frozen GR00T N1.5 policy executes one
atomic task, and the simulator's own success check decides the episode.

v1 scope
--------
The repo currently has a single atomic env (`PickPlaceCounterToCabinet`), and
`atomic_seen/checkpoint-60000` is an atomic policy: it executes one full
pick-and-place from one instruction and cannot be driven stage by stage. So
System2's phase list is not executed phase by phase. Instead System2 decides
which object goes where, and its phases are folded into one instruction in the
official robocasa phrasing:

    ["robot picks up cup", "robot moves towards cabinet",
     "robot places cup in cabinet"]
        -> "Pick the cup from the counter and place it in the cabinet."

That folded sentence is the only thing System1 sees, so System2's output drives
the execution rather than decorating the trace. Multi-atomic environments
(open -> pick -> close) are the v2 target, where each folded instruction maps
to its own env.

A single episode is not a measurement: the official single-episode success rate
for this task is 63%, so `--seeds` runs several scenes and prints a rate.

Usage (from the project root):

    export MUJOCO_GL=egl
    python -u scripts/sim/run_hierarchical_closed_loop.py --seeds 0,1,2
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

from PIL import Image

from vla.data.jsonl_io import write_jsonl
from vla.paths import gr00t_ckpt, system2_base, system2_lora
from vla.sim.instruction_catalog import load_instruction_catalog, match_catalog_task
from vla.sim.horizons import OFFICIAL_ACTION_STEPS, resolve_max_steps
from vla.sim.observations import read_agentview_rgb, read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.rollout import run_rollout
from vla.sim.success import episode_success
from vla.system1.gr00t_atomic_policy import Gr00tN15AtomicSystem1
from vla.system2.instruction_folding import fold_to_atomic_instruction
from vla.system2.qwen2vl_lora_planner import System2Qwen2VLPlanner

FALLBACK_INSTRUCTION = "Pick the item from the counter and place it in the cabinet."


def run_episode(env_name: str, split: str, seed: int, planner, policy,
                catalog: Dict[str, str], max_steps: int, replan_steps: int) -> Dict[str, Any]:
    """One closed-loop episode. Returns its trace record."""
    env = make_env(env_name, split, seed)
    obs = reset_env(env)
    try:
        frame = read_agentview_rgb(obs)
        if frame is None:
            return {"type": "error", "seed": seed, "error": "no agent-view frame"}

        high_instruction = read_task_instruction(obs, FALLBACK_INSTRUCTION)
        print(f"\n[episode seed={seed}] annotation={high_instruction!r}")

        # -------- System2 plans from the reset frame --------
        raw_output, subtasks = planner.plan(Image.fromarray(frame), high_instruction)
        print(f"[System2 raw] {raw_output.strip()}")
        print(f"[System2] {len(subtasks)} subtask(s): {subtasks}")
        if not subtasks:
            print("[System2] empty subtask list, falling back to the annotation")

        atomic_instruction = fold_to_atomic_instruction(subtasks, high_instruction)
        canonical_task = match_catalog_task(atomic_instruction, catalog)
        print(f"[System2 -> System1] {atomic_instruction!r} (canonical={canonical_task})")

        # -------- frozen GR00T executes the folded instruction --------
        rollout = run_rollout(
            env, policy, obs, atomic_instruction,
            max_steps=max_steps, replan_steps=replan_steps,
        )

        # -------- the simulator decides the episode --------
        success = episode_success(env)
        print(f"[episode seed={seed}] policy_done={rollout.success} success={success}")

        return {
            "type": "episode",
            "seed": seed,
            "annotation": high_instruction,
            "raw_output": raw_output,
            "subtasks": subtasks,
            "atomic_instruction": atomic_instruction,
            "canonical_task": canonical_task,
            "policy_done": rollout.success,
            "episode_success": success,
        }
    finally:
        env.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="0",
                        help="comma separated env seeds, default 0")
    parser.add_argument("--env-name", default="PickPlaceCounterToCabinet")
    parser.add_argument("--split", default="target")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="step budget; default is the task's official horizon")
    parser.add_argument("--replan-steps", type=int, default=OFFICIAL_ACTION_STEPS,
                        help="actions consumed per predicted chunk (official: 16)")
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--system1-device", default="cuda")
    parser.add_argument("--system2-device", default="cuda",
                        help="2B fp32 is ~10 GB, the A100 has 40 GB")
    parser.add_argument("--catalog", default=None,
                        help="instruction catalog json; defaults to configs/")
    parser.add_argument("--output-trace", default="./outputs/closed_loop_trace.jsonl")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    catalog = load_instruction_catalog(args.catalog)

    # Models load once and are reused across seeds; only the simulator is
    # recreated per episode, so a failure cannot be blamed on stale env state.
    planner = System2Qwen2VLPlanner(
        base_model=system2_base(), lora_path=system2_lora(), device=args.system2_device)
    policy = Gr00tN15AtomicSystem1(
        model_path=gr00t_ckpt(),
        denoising_steps=args.denoising_steps,
        device=args.system1_device,
    )

    max_steps = resolve_max_steps(args.env_name, args.max_steps)
    print(f"Start hierarchical closed loop over seeds {seeds} "
          f"(budget {max_steps} steps, {args.replan_steps} actions per chunk) ...")
    records: List[Dict[str, Any]] = []
    successes = 0
    for seed in seeds:
        record = run_episode(args.env_name, args.split, seed, planner, policy, catalog,
                             max_steps, args.replan_steps)
        records.append(record)
        if record.get("episode_success"):
            successes += 1
        write_jsonl(args.output_trace, records)

    total = len(seeds)
    print(
        f"\nclosed loop success rate: {successes}/{total} "
        f"({successes / total:.2f}), trace saved to {args.output_trace}"
    )


if __name__ == "__main__":
    main()
