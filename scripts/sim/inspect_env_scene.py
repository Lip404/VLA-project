"""Inspect an env at reset: its instruction, an object inventory and the three camera views.

Dump what a given env looks like at reset, plus whatever object inventory can
be scraped from it.

The two-stage plan now rests on running two already-verified atomic subtasks back
to back inside a single scene, so we need to know how many manipulable objects a
scene actually contains. Earlier attempts to enumerate objects programmatically
all came up empty (raw.objects only holds generic names, body_names only shows
obj_main), so this dumps camera frames as the reliable fallback and tries several
inventory routes in order, degrading quietly.

Usage (from the project root):

    export MUJOCO_GL=egl
    python -u scripts/sim/inspect_env_scene.py --env robocasa/PickPlaceCounterToCabinet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from vla.sim.observations import read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env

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

    env = make_env(args.env, args.split, args.seed)
    obs = reset_env(env)

    print(f"[instruction] {read_task_instruction(obs, allow_generic_annotation=False)!r}", flush=True)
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