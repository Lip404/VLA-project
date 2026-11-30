"""
sim_closed_loop.py

Hierarchical closed loop on the real simulator: System2 (Qwen2-VL + subtask
LoRA) plans subtasks, a frozen GR00T N1.5 policy executes each one, and the
subtask judge decides whether it counts as done.

System1 lives in `scripts/sim/system1_gr00t_n15_atomic.py` (adapter) and the
subtask verdicts in `scripts/sim/system1_gr00t_n15_atomic_checks.py`. The v0
hand-written path (`v0_subtask_rule_mapping.py` + `v0_system1_scripted_rules.py`)
stays frozen on disk and is no longer imported here.

The env is built through the robocasa gym wrapper so the observation already
carries GR00T-format keys (`video.*`, `state.*`, `annotation.*`). The old
`create_env` path emitted robosuite keys and is incompatible with the adapter.

System2 emits a free-form sentence. v1 injects it into the policy language
slot unchanged; the atomic instruction catalog is only consulted to record
whether the sentence already matches an official phrasing, so later alignment
work can be measured against this baseline.

Usage (on the card, inside `robocasa_env`, from the project root):

    export MUJOCO_GL=glx
    xvfb-run -a -s "-screen 0 1280x1024x24" python scripts/sim/sim_closed_loop.py
"""

from __future__ import annotations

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

# local imports
from vla.vlm_backbone.qwen2vl_backbone import Qwen2VLBackbone
from scripts.planner.planner_online_runtime import system2_step
from scripts.sim.system1_gr00t_n15_atomic import Gr00tN15AtomicSystem1
from scripts.sim.system1_gr00t_n15_atomic_checks import episode_success, judge_subtask


def save_trace(trace_list: List[Dict], output_path: str) -> None:
    """Save the episode trace as jsonl, compatible with the offline trace format."""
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
    sample the first reset gives. Reach checks can be reintroduced later
    through `env.unwrapped` if a bad sample turns out to dominate failures.
    """
    env = gym.make(f"robocasa/{env_name}", split=split, seed=seed)
    obs, _info = env.reset()
    return env, obs


def main() -> None:
    # ================== Config ==================
    ENV_NAME = "PickPlaceCounterToCabinet"
    SPLIT = "target"
    SEED = 0
    HIGH_LEVEL_INSTRUCTION = "Pick the tongs from the counter and place it in the cabinet."

    CHECKPOINT = (
        "/root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/"
        "target_posttraining/atomic_seen/checkpoint-60000"
    )
    CATALOG_PATH = "scripts/sim/robocasa_atomic_instruction_catalog.json"
    OUTPUT_TRACE_PATH = "./outputs/sim_trace_gr00t.jsonl"

    MAX_PLANNING_ROUNDS = 5      # upper bound on System2 planning rounds
    SKILL_STEP_BUDGET = 300      # env-step budget for a single subtask
    MAX_RETRY_PER_SUBTASK = 2     # give up after N consecutive failures
    REPLAN_STEPS = 5              # actions consumed per predicted chunk
    DENOISING_STEPS = 4

    SYSTEM1_DEVICE = "cuda"
    SYSTEM2_DEVICE = "cpu"        # MPS segfaults on multi-frame Qwen2-VL inference

    PROMPT_TEMPLATE = (
        "Given image observation. High-level task: {instruction}. "
        "Subtasks that have ALREADY BEEN FINISHED: [{done_subtasks}]. "
        "Rules you MUST strictly follow: "
        "1. ONLY output subtasks that still NEED to be executed. "
        "2. NEVER repeat any subtask from the already-finished list. "
        "3. If NO subtasks remain to do, output empty json array: []. "
        "4. Output only pure json array, no extra explanation text."
    )

    catalog = load_catalog(CATALOG_PATH)
    trace_list: List[Dict] = []

    # done_subtasks is the single source of truth handed to System2.
    # todo_subtasks is left empty on purpose: the planner decides what comes next.
    todo_subtasks: List[str] = []
    done_subtasks: List[str] = []

    env, obs = build_env(ENV_NAME, SPLIT, SEED)
    current_rgb_image = Gr00tN15AtomicSystem1._read_rgb(obs)
    if current_rgb_image is None:
        env.close()
        raise RuntimeError("env reset returned no right agent-view frame")

    policy = Gr00tN15AtomicSystem1(
        model_path=CHECKPOINT,
        denoising_steps=DENOISING_STEPS,
        device=SYSTEM1_DEVICE,
        replan_steps=REPLAN_STEPS,
    )

    backbone = Qwen2VLBackbone(
        model_name="Qwen/Qwen2-VL-2B-Instruct",
        lora_path="./weights/system2_subtask_lora",
        device=SYSTEM2_DEVICE,
    )

    print("Start GR00T hierarchical closed loop ...")

    last_subtask: Optional[str] = None
    retry_count = 0

    try:
        for round_idx in range(MAX_PLANNING_ROUNDS):
            # -------- Step 1: System2 planning --------
            pil_obs = Image.fromarray(current_rgb_image)
            s2_result = system2_step(
                backbone=backbone,
                image_path=None,
                image=pil_obs,
                high_instruction=HIGH_LEVEL_INSTRUCTION,
                todo_subtasks=todo_subtasks,
                done_subtasks=done_subtasks,
                prompt_template=PROMPT_TEMPLATE,
            )
            trace_list.append(s2_result["trace_record"])

            if s2_result["parse_error"] is not None:
                print(f"[System2 parse error] abort episode: {s2_result['parse_error']}")
                break

            active_subtask = s2_result["need_execute_subtask"]
            # The planner running out of subtasks ends the episode, but it does
            # not prove success; the simulator's own check decides that.
            if active_subtask is None:
                print("[System2] no remaining subtasks")
                break

            if active_subtask != last_subtask:
                last_subtask = active_subtask
                retry_count = 0

            canonical_task = match_canonical(active_subtask, catalog)
            print(
                f"round {round_idx}: subtask={active_subtask!r} "
                f"canonical_task={canonical_task}"
            )

            # -------- Step 2: frozen GR00T executes one subtask --------
            # No skill mapping: the sentence goes straight into the policy
            # language slot, which is the behaviour under test.
            subtask_done, rgb = policy.execute(
                env,
                obs,
                active_subtask,
                max_steps=SKILL_STEP_BUDGET,
                replan_steps=REPLAN_STEPS,
            )

            # -------- Step 3: judge the subtask --------
            # The raw env is passed because gym wrappers hide underscore
            # attributes such as `_check_success`.
            verdict = judge_subtask(
                getattr(env, "unwrapped", env),
                policy.last_obs if policy.last_obs is not None else obs,
                active_subtask,
                info=policy.last_info,
            )
            trace_list.append(
                {
                    "type": "subtask_verdict",
                    "round": round_idx,
                    "subtask": active_subtask,
                    "canonical_task": canonical_task,
                    "done": bool(verdict.done),
                    "reason": verdict.reason,
                    "subtask_type": verdict.subtask_type,
                    "probes": verdict.probes,
                }
            )

            # Chain the next round onto the freshest observation.
            if policy.last_obs is not None:
                obs = policy.last_obs
            if rgb is not None:
                current_rgb_image = rgb

            # -------- Step 4: state machine --------
            if subtask_done or verdict.done:
                done_subtasks.append(active_subtask)
                print(f"[System1] subtask done: {active_subtask}")
            else:
                retry_count += 1
                print(
                    f"[System1] subtask failed ({retry_count}/{MAX_RETRY_PER_SUBTASK}): "
                    f"{active_subtask}"
                )
                if retry_count >= MAX_RETRY_PER_SUBTASK:
                    print("[System1] retry budget exhausted, abort episode")
                    break
    finally:
        env_success = episode_success(getattr(env, "unwrapped", env))
        save_trace(trace_list, OUTPUT_TRACE_PATH)
        print(
            f"closed loop finished (success={env_success}), "
            f"trace saved to {OUTPUT_TRACE_PATH}"
        )
        env.close()


if __name__ == "__main__":
    main()
