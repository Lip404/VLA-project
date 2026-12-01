"""sim_closed_loop.py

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

Usage (on the card, inside the venv, from the project root):

    export MUJOCO_GL=glx
    xvfb-run -a -s "-screen 0 1280x1024x24" python -u scripts/sim/sim_closed_loop.py
    xvfb-run -a -s "-screen 0 1280x1024x24" python -u scripts/sim/sim_closed_loop.py --seeds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this file directly as `python scripts/sim/sim_closed_loop.py`:
# put the project root (scripts/sim -> scripts -> root) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import os
from typing import Any, Dict, List, Optional

import gymnasium as gym  # noqa: F401  (registers robocasa envs on import)
import robocasa  # noqa: F401
from PIL import Image

from scripts.planner.system2_qwen2vl_planner import (
    System2Qwen2VLPlanner,
    fold_to_atomic_instruction,
)
from scripts.sim.system1_gr00t_n15_atomic import Gr00tN15AtomicSystem1
from scripts.sim.system1_gr00t_n15_atomic_checks import episode_success

# Loop-level constants. Kept at module scope because `run_episode()` reads them;
# only the model paths are per-run config.
FALLBACK_INSTRUCTION = "Pick the item from the counter and place it in the cabinet."
MAX_STEPS = 750        # full atomic task budget, same as the eval client
REPLAN_STEPS = 5       # actions consumed per predicted chunk
DENOISING_STEPS = 4


def save_trace(trace_list: List[Dict], output_path: str) -> None:
    """Save the episode traces as jsonl, one record per line."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for record in trace_list:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_catalog(path: str) -> Dict[str, str]:
    """Return task_name -> canonical_instruction for the filled catalog entries.

    A missing or partially filled catalog is not an error: alignment reporting
    simply degrades to "unknown". This keeps the loop runnable before the
    on-card capture has been done.
    """
    if not os.path.exists(path):
        print(f"[catalog] not found at {path}; alignment check disabled")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            catalog = json.load(f)
    except Exception as exc:
        print(f"[catalog] unreadable ({type(exc).__name__}: {exc}); alignment check disabled")
        return {}

    filled = {
        entry["task_name"]: entry["canonical_instruction"]
        for entry in catalog.get("atomic_seen", [])
        if entry.get("canonical_instruction")
    }
    print(f"[catalog] {len(filled)} canonical instruction(s) loaded from {path}")
    return filled


def _normalize_sentence(text: str) -> str:
    """Lowercase, strip, collapse whitespace, drop trailing punctuation."""
    sentence = " ".join(str(text or "").lower().strip().split())
    return sentence.rstrip(" .,;:!?")


def match_canonical(instruction: str, catalog: Dict[str, str]) -> Optional[str]:
    """Return the task_name whose official phrasing equals this instruction."""
    target = _normalize_sentence(instruction)
    for task_name, canonical in catalog.items():
        if _normalize_sentence(canonical) == target:
            return task_name
    return None


def build_env(env_name: str, split: str, seed: int):
    """Wrapped RoboCasa env plus its first observation.

    Deliberately no reach filtering: the wrapper does not expose world-frame
    object/ee positions, and the official eval client also takes whatever
    sample the first reset gives.

    `reset()` returns `(obs, info)` through the gym wrapper but the bare
    observation mapping through the native robosuite env (docs section 4),
    so both shapes are accepted here.
    """
    env = gym.make(f"robocasa/{env_name}", split=split, seed=seed)
    result = env.reset()
    if isinstance(result, tuple) and len(result) == 2:
        obs, _info = result
    else:
        obs = result
    return env, obs


def read_task_instruction(obs: Dict[str, Any], fallback: str) -> str:
    """Pick the robocasa annotation instruction out of the observation.

    The wrapper carries `annotation.human.task_description`; older wrappers used
    a slightly different key, so this scans for the annotation string instead of
    hardcoding one path.
    """
    for key, value in obs.items():
        if isinstance(value, str) and "annotation" in key and "task_description" in key:
            return value
    for key, value in obs.items():
        if isinstance(value, str) and "annotation" in key:
            return value
    return fallback


def run_episode(env_name: str, split: str, seed: int, planner, policy,
                catalog: Dict[str, str]) -> Dict[str, Any]:
    """One closed-loop episode. Returns its trace records plus the verdict."""
    env, obs = build_env(env_name, split, seed)
    try:
        frame = Gr00tN15AtomicSystem1._read_rgb(obs)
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
        canonical_task = match_canonical(atomic_instruction, catalog)
        print(f"[System2 -> System1] {atomic_instruction!r} (canonical={canonical_task})")

        # -------- frozen GR00T executes the folded instruction --------
        policy_done, _rgb = policy.execute(
            env, obs, atomic_instruction,
            max_steps=MAX_STEPS, replan_steps=REPLAN_STEPS,
        )

        # -------- the simulator decides the episode --------
        success = bool(episode_success(getattr(env, "unwrapped", env)))
        print(f"[episode seed={seed}] policy_done={policy_done} success={success}")

        return {
            "type": "episode",
            "seed": seed,
            "annotation": high_instruction,
            "raw_output": raw_output,
            "subtasks": subtasks,
            "atomic_instruction": atomic_instruction,
            "canonical_task": canonical_task,
            "policy_done": bool(policy_done),
            "episode_success": success,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0",
                        help="comma separated env seeds, default 0")
    parser.add_argument("--output-trace", default="./outputs/sim_trace_v1.jsonl")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    ENV_NAME = "PickPlaceCounterToCabinet"
    SPLIT = "target"

    CHECKPOINT = (
        "/root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/"
        "target_posttraining/atomic_seen/checkpoint-60000"
    )
    SYSTEM2_BASE = "/root/weights/Qwen2-VL-2B-Instruct"
    SYSTEM2_LORA = "/root/weights/system2_subtask_lora"
    CATALOG_PATH = "scripts/sim/robocasa_atomic_instruction_catalog.json"


    SYSTEM1_DEVICE = "cuda"
    SYSTEM2_DEVICE = "cuda"   # 2B fp32 is ~10 GB, the A100 has 40 GB

    catalog = load_catalog(CATALOG_PATH)

    # Models load once and are reused across seeds; only the simulator is
    # recreated per episode, so a failure cannot be blamed on stale env state.
    planner = System2Qwen2VLPlanner(
        base_model=SYSTEM2_BASE, lora_path=SYSTEM2_LORA, device=SYSTEM2_DEVICE)
    policy = Gr00tN15AtomicSystem1(
        model_path=CHECKPOINT,
        denoising_steps=DENOISING_STEPS,
        device=SYSTEM1_DEVICE,
        replan_steps=REPLAN_STEPS,
    )

    print(f"Start hierarchical closed loop over seeds {seeds} ...")
    records: List[Dict] = []
    successes = 0
    for seed in seeds:
        record = run_episode(ENV_NAME, SPLIT, seed, planner, policy, catalog)
        records.append(record)
        if record.get("episode_success"):
            successes += 1
        save_trace(records, args.output_trace)

    total = len(seeds)
    print(
        f"\nclosed loop success rate: {successes}/{total} "
        f"({successes / total:.2f}), trace saved to {args.output_trace}"
    )


if __name__ == "__main__":
    main()
