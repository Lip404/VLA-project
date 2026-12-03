"""Dump what a given env looks like at reset, plus whatever object inventory can
be scraped from it.

The two-stage plan now rests on running two already-verified atomic subtasks back
to back inside a single scene, so we need to know how many manipulable objects a
scene actually contains. Earlier attempts to enumerate objects programmatically
all came up empty (raw.objects only holds generic names, body_names only shows
obj_main), so this dumps camera frames as the reliable fallback and tries several
inventory routes in order, degrading quietly.

Usage (card, inside venv, from the project root):

    export MUJOCO_GL=egl
    python -u scripts/sim/dump_env_view.py --env robocasa/PickPlaceCounterToCabinet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym
import numpy as np
import robocasa  # noqa: F401
from PIL import Image

CAMS = ["robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"]


def inventory(u) -> dict:
    found: dict = {}

    try:
        found["objects_attr"] = sorted(u.objects.keys())
    except Exception as exc:  # noqa: BLE001
        found["objects_attr"] = f"unavailable: {exc!r}"

    for attr in ("obj_set", "init_robot_base_ref", "fixtures"):
        obj = getattr(u, attr, None)
        if obj is None:
            continue
        try:
            if isinstance(obj, dict):
                found[attr] = sorted(obj.keys())
            else:
                found[attr] = type(obj).__name__
        except Exception as exc:  # noqa: BLE001
            found[attr] = f"unavailable: {exc!r}"

    try:
        bodies = [
            n for n in u.sim.model.body_names
            if n.startswith(("obj", "pan", "pot", "bowl", "plate", "cab", "stove"))
        ]
        found["bodies"] = sorted(set(bodies))[:40]
    except Exception as exc:  # noqa: BLE001
        found["bodies"] = f"unavailable: {exc!r}"

    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="target")
    args = parser.parse_args()

    env = gym.make(args.env, split=args.split, seed=args.seed)
    result = env.reset()
    obs = result[0] if isinstance(result, tuple) else result

    print(f"[instruction] {obs.get('annotation.human.task_description')!r}", flush=True)
    print("[inventory] " + json.dumps(inventory(env.unwrapped), ensure_ascii=False), flush=True)

    tag = args.env.split("/")[-1].lower()
    out = Path("./outputs/views")
    out.mkdir(parents=True, exist_ok=True)
    for cam in CAMS:
        key = f"video.{cam}"
        if key not in obs:
            continue
        arr = np.asarray(obs[key])
        if arr.ndim == 4:
            arr = arr[0]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        path = out / f"{tag}_{cam}.png"
        Image.fromarray(arr).save(path)
        print(f"[frame] {path}", flush=True)

    env.close()


if __name__ == "__main__":
    main()