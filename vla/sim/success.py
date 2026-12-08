"""The one definition of "did the episode succeed".

The simulator decides, never a model. The wrapped robocasa gym env publishes
success in `info["success"]`; when the info dict has no such key the underlying
env's own `_check_success()` is asked. gymnasium wrappers do not forward
attributes that start with an underscore, so the call goes to `env.unwrapped`.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def check_env_success(env: Any) -> bool:
    """Ask the simulator's own `_check_success()`. Any failure counts as False.

    The result is reduced with `.any()` because some envs return an array.
    """
    target = getattr(env, "unwrapped", env)
    check = getattr(target, "_check_success", None)
    if check is None:
        return False
    try:
        return bool(np.asarray(check()).any())
    except Exception:  # noqa: BLE001 - a broken check must never crash a rollout
        return False


def episode_success(env: Any, info: Optional[Dict[str, Any]] = None) -> bool:
    """Env-level success: prefer `info["success"]`, then `_check_success()`."""
    if info is not None and bool(info.get("success", False)):
        return True
    return check_env_success(env)
