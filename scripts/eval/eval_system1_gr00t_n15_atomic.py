"""
eval_system1_gr00t_n15_atomic.py

Multi-episode success-rate evaluation for the frozen GR00T N1.5 atomic
policy, driven through the project adapter.

This mirrors the verified one-episode setup recorded in
`docs/GR00T_SETUP_NOTES.md`: data config `panda_omron`, embodiment
`new_embodiment`, denoising steps 4, action horizon 16, task horizon 750.
The policy drives the episode continuously (no System-2 subtask boundary);
this script measures the checkpoint's raw atomic success rate before the
hierarchical loop is wired on top.

Usage (on the card, inside `robocasa_env`):

    export MUJOCO_GL=glx
    xvfb-run -a -s "-screen 0 1280x1024x24" python \
        scripts/eval/eval_system1_gr00t_n15_atomic.py \
        --checkpoint /root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000 \
        --env-name PickPlaceCounterToCabinet \
        --n-episodes 5

Optional instruction injection test: pass `--instruction` to override the
wrapper annotation with a System2-style free-form sentence.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

# Allow running this file directly: put the project root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import gymnasium as gym  # noqa: F401  (registers robocasa envs on import)
import robocasa  # noqa: F401

from robocasa.utils.env_utils import convert_action

from scripts.sim.system1_gr00t_n15_atomic import (
    Gr00tN15AtomicSystem1,
    LANGUAGE_KEY,
)
from scripts.sim.system1_gr00t_n15_atomic_checks import judge_subtask


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="local GR00T checkpoint dir")
    parser.add_argument("--env-name", default="PickPlaceCounterToCabinet")
    parser.add_argument("--split", default="target", choices=["pretrain", "target"])
    parser.add_argument("--n-episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=750)
    parser.add_argument("--replan-steps", type=int, default=5)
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
        "--output-trace", default="./outputs/eval_gr00t_atomic_trace.jsonl"
    )
    return parser.parse_args()


def _read_right_view(obs: Dict[str, Any]) -> Optional[np.ndarray]:
    wrapper_key = "video.robot0_agentview_right"
    if wrapper_key in obs:
        return np.asarray(obs[wrapper_key])
    raw_key = "robot0_agentview_right_image"
    if raw_key in obs:
        return np.asarray(obs[raw_key])[::-1]
    return None


def run_episode(
    policy: Gr00tN15AtomicSystem1,
    env: gym.Env,
    instruction_override: Optional[str],
    max_steps: int,
    replan_steps: int,
    video_dir: Optional[str],
    episode_id: int,
) -> Dict[str, Any]:
    """Run one episode; return a trace record. Does not close the env."""
    obs, _info = env.reset()
    instruction = instruction_override or obs.get(LANGUAGE_KEY, "")
    plan: Deque[np.ndarray] = collections.deque()
    frames: List[np.ndarray] = []

    success = False
    steps = 0
    last_info: Dict[str, Any] = {}

    for steps in range(1, max_steps + 1):
        if not plan:
            chunk = policy.act(obs, instruction)
            for t in range(min(replan_steps, chunk.shape[0])):
                plan.append(chunk[t])

        action_vec = plan.popleft()
        action_dict = convert_action(action_vec)
        obs, _reward, terminated, truncated, last_info = env.step(action_dict)

        frame = _read_right_view(obs)
        if frame is not None:
            frames.append(frame)

        success = bool(last_info.get("success", False))
        if success or terminated or truncated:
            break

    verdict = judge_subtask(env, obs, instruction, info=last_info)
    # `success` from the env signal wins; keep the judge probes in the trace.
    success = success or verdict.done

    record: Dict[str, Any] = {
        "episode_id": episode_id,
        "env_name": env.unwrapped.__class__.__name__,
        "instruction": instruction,
        "success": success,
        "steps": steps,
        "subtask_type": verdict.subtask_type,
        "probes": verdict.probes,
    }

    if video_dir and frames:
        os.makedirs(video_dir, exist_ok=True)
        video_path = os.path.join(video_dir, f"episode_{episode_id:03d}.mp4")
        try:
            import imageio.v3 as iio

            with iio.imopen(video_path, "w", plugin="pyav") as video:
                video.init_video_stream("h264", fps=10)
                for frame in frames:
                    video.write_frame(frame)
            record["video_path"] = video_path
        except Exception as exc:  # video is optional; never fail the eval on it
            record["video_error"] = f"{type(exc).__name__}: {exc}"

    return record


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)

    policy = Gr00tN15AtomicSystem1(
        model_path=args.checkpoint,
        embodiment_tag="new_embodiment",
        denoising_steps=args.denoising_steps,
        device=args.device,
        replan_steps=args.replan_steps,
    )

    env = gym.make(
        f"robocasa/{args.env_name}",
        split=args.split,
        seed=args.seed,
    )

    records: List[Dict[str, Any]] = []
    try:
        for episode_id in range(args.n_episodes):
            record = run_episode(
                policy=policy,
                env=env,
                instruction_override=args.instruction,
                max_steps=args.max_steps,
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

    os.makedirs(os.path.dirname(args.output_trace) or ".", exist_ok=True)
    with open(args.output_trace, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"success rate: {success_rate:.2f} ({sum(successes)}/{len(successes)})")
    print(f"trace saved to {args.output_trace}")


if __name__ == "__main__":
    main()
