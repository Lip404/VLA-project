"""Measure how far the robot actually is from the RestockPantry targets.

RestockPantry scores 0/3 with the shipped plural instruction and 0/3 again when
the same task is split into one clause per can, while PickPlaceCounterToCabinet
scores 3/3 with nearly identical wording. So the wording is not the separator;
the scene is. The leading candidate is reach: if both cans sit beyond the arm's
range and the policy never translates its base, nothing can happen whatever the
sentence says.

Positions are read from the observation contract rather than from robot internals
(`state.base_position`, `state.end_effector_position_relative`), because the
robot-attribute names differ between builds and are not worth guessing at.

Usage (from the project root):

    export MUJOCO_GL=egl
    python -u experiments/restock_pantry/measure_reach_geometry.py
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from vla.sim.observations import read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env


def as_xyz(value) -> np.ndarray | None:
    try:
        arr = np.asarray(value, dtype=float).reshape(-1)
        return arr[:3] if arr.size >= 3 else None
    except Exception:  # noqa: BLE001
        return None


def obj_pos(u, name: str) -> np.ndarray | None:
    try:
        return np.asarray(u.sim.data.get_body_xpos(u.objects[name].root_body), dtype=float)[:3]
    except Exception:  # noqa: BLE001
        return None


def flat(a, b):
    if a is None or b is None:
        return None
    return round(float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2])), 4)


def r(v):
    return None if v is None else np.round(v, 4).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", default="target")
    args = parser.parse_args()

    env = make_env("RestockPantry", args.split, args.seed)
    obs = reset_env(env)
    u = env.unwrapped

    print(f"[instruction] {read_task_instruction(obs, allow_generic_annotation=False)!r}", flush=True)

    base = as_xyz(obs.get("state.base_position"))
    ee_rel = as_xyz(obs.get("state.end_effector_position_relative"))
    eef = None if base is None or ee_rel is None else base + ee_rel

    try:
        cab = np.asarray(u.sim.data.get_body_xpos(u.cab.root_body), dtype=float)[:3]
    except Exception:  # noqa: BLE001
        cab = None

    info = {
        "base": r(base),
        "eef_est": r(eef),
        "cab": r(cab),
        "cab_to_base": flat(cab, base),
        "cab_to_eef": flat(cab, eef),
    }
    for name in ("obj1", "obj2"):
        pos = obj_pos(u, name)
        info[name] = r(pos)
        info[f"{name}_to_base"] = flat(pos, base)
        info[f"{name}_to_eef"] = flat(pos, eef)
        info[f"{name}_to_cab"] = flat(pos, cab)

    print("[geometry] " + json.dumps(info, ensure_ascii=False), flush=True)
    env.close()


if __name__ == "__main__":
    main()