"""Creating and resetting RoboCasa envs through the gym wrapper.

One place for `gym.make`, so the split, seed and name-prefix handling cannot
drift between the closed loop, the probes and the evaluators. gymnasium and
robocasa are imported inside `make_env` so that importing this module (and
anything that imports it) works on a machine without the simulator.
"""

from __future__ import annotations

from typing import Any, Dict


def make_env(env_name: str, split: str = "target", seed: int = 0):
    """Build a wrapped RoboCasa env. Does not reset it.

    `env_name` may be bare (`PickPlaceCounterToCabinet`) or registry-style
    (`robocasa/PickPlaceCounterToCabinet`).

    `split` must be passed explicitly in practice: `gym.make` otherwise
    defaults to "test", which robocasa rejects with a ValueError.
    """
    import gymnasium as gym
    import robocasa  # noqa: F401  (registers the robocasa envs on import)

    name = env_name if "/" in env_name else f"robocasa/{env_name}"
    return gym.make(name, split=split, seed=seed)


def reset_env(env) -> Dict[str, Any]:
    """Reset and return just the observation.

    `reset()` returns `(obs, info)` through the gym wrapper but the bare
    observation mapping through the native robosuite env, so both shapes are
    accepted.
    """
    result = env.reset()
    if isinstance(result, tuple):
        return result[0]
    return result
