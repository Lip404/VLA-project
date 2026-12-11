"""
eval_system1_atomic_success.py

Multi-episode success-rate evaluation for the frozen GR00T N1.5 atomic
policy, driven through the project adapter.

This mirrors the verified one-episode setup recorded in
`docs/gr00t_setup_notes.md`: data config `panda_omron`, embodiment
`new_embodiment`, denoising steps 4, action horizon 16. The step budget is the
task's official horizon and the whole 16-action chunk is executed, as in the
official eval client (`vla.sim.horizons`).
The policy drives the episode continuously (no System-2 subtask boundary);
this script measures the checkpoint's raw atomic success rate before the
hierarchical loop is wired on top.

Usage (from the project root):

    export MUJOCO_GL=egl
    python scripts/eval/eval_system1_atomic_success.py \
        --env-name PickPlaceCounterToCabinet \
        --n-episodes 5

The checkpoint is located by `vla.paths.gr00t_ckpt()`, which handles both the
nested matpool layout and the flattened Colab one. Override with --checkpoint or
$GR00T_CKPT when the weights live somewhere else.

Optional instruction injection test: pass `--instruction` to override the
wrapper annotation with a System2-style free-form sentence.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List, Optional

import numpy as np

from vla.data.jsonl_io import write_jsonl
from vla.paths import gr00t_ckpt
from vla.sim.horizons import OFFICIAL_ACTION_STEPS, resolve_max_steps
from vla.sim.observations import read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.rollout import run_rollout
from vla.sim.trace_diagnostics import classify_subtask, probe_state
from vla.system1.gr00t_atomic_policy import Gr00tN15AtomicSystem1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="local GR00T checkpoint dir; defaults to $GR00T_CKPT or the auto-detected layout",
    )
    parser.add_argument("--env-name", default="PickPlaceCounterToCabinet")
    parser.add_argument("--split", default="target", choices=["pretrain", "target"])
    parser.add_argument("--n-episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="step budget; default is the task's official horizon")
    parser.add_argument("--replan-steps", type=int, default=OFFICIAL_ACTION_STEPS)
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--instruction",
        default=None,
        help="override the wrapper annotation; free-form System2 sentence for the injection test",
    )
    parser.add_argument("--video-dir", default=None, help="optional mp4 output dir")
    parser.add_argument(
        "--output-trace", default="./outputs/eval_system1_atomic_trace.jsonl"
    )
    return parser.parse_args()


def save_video(frames: List[np.ndarray], video_path: str, record: Dict[str, Any]) -> None:
    """Write an mp4 of the episode. Video is optional; it never fails the eval."""
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    try:
        import imageio.v3 as iio

        with iio.imopen(video_path, "w", plugin="pyav") as video:
            video.init_video_stream("h264", fps=10)
            for frame in frames:
                video.write_frame(frame)
        record["video_path"] = video_path
    except Exception as exc:  # noqa: BLE001
        record["video_error"] = f"{type(exc).__name__}: {exc}"


def run_episode(
    policy: Gr00tN15AtomicSystem1,
    env: Any,
    instruction_override: Optional[str],
    max_steps: int,
    replan_steps: int,
    video_dir: Optional[str],
    episode_id: int,
) -> Dict[str, Any]:
    """Run one episode; return a trace record. Does not close the env."""
    obs = reset_env(env)
    instruction = instruction_override or read_task_instruction(
        obs, fallback="", allow_generic_annotation=False)

    rollout = run_rollout(
        env, policy, obs, instruction,
        max_steps=max_steps, replan_steps=replan_steps,
        collect_frames=bool(video_dir),
    )

    record: Dict[str, Any] = {
        "episode_id": episode_id,
        "env_name": env.unwrapped.__class__.__name__,
        "instruction": instruction,
        "success": rollout.success,
        "steps": rollout.steps,
        "step_budget": max_steps,
        "replan_steps": replan_steps,
        "subtask_type": classify_subtask(instruction),
        "probes": probe_state(rollout.obs),
    }

    if video_dir and rollout.frames:
        save_video(rollout.frames,
                   os.path.join(video_dir, f"episode_{episode_id:03d}.mp4"), record)
    return record


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    policy = Gr00tN15AtomicSystem1(
        model_path=args.checkpoint or gr00t_ckpt(),
        embodiment_tag="new_embodiment",
        denoising_steps=args.denoising_steps,
        device=args.device,
    )
    max_steps = resolve_max_steps(args.env_name, args.max_steps)
    print(f"step budget {max_steps}, {args.replan_steps} actions per chunk")
    env = make_env(args.env_name, args.split, args.seed)

    records: List[Dict[str, Any]] = []
    try:
        for episode_id in range(args.n_episodes):
            record = run_episode(
                policy=policy,
                env=env,
                instruction_override=args.instruction,
                max_steps=max_steps,
                replan_steps=args.replan_steps,
                video_dir=args.video_dir,
                episode_id=episode_id,
            )
            records.append(record)
            print(
                f"episode {episode_id + 1}/{args.n_episodes}: "
                f"success={record['success']} steps={record['steps']}"
            )
    finally:
        env.close()

    successes = [r["success"] for r in records]
    success_rate = float(np.mean(successes)) if successes else 0.0

    write_jsonl(args.output_trace, records)
    print(f"success rate: {success_rate:.2f} ({sum(successes)}/{len(successes)})")
    print(f"trace saved to {args.output_trace}")


if __name__ == "__main__":
    main()
