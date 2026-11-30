"""
system1_gr00t_n15_atomic_checks.py

Subtask completion judges for the frozen-GR00T System-1 path.

This file sits between the adapter (`system1_gr00t_n15_atomic.py`) and the
closed loop. The adapter predicts actions; these judges decide whether the
latest subtask counts as finished, so the closed loop can update its
`done_subtasks` list.

v1 policy: keep the judge thin. The episode verdict comes from the env's own
success signal (`info["success"]`, falling back to `env._check_success()`),
exactly like the real-simulator v0 loop. Finer pick/place probes (object
lifted, object inside target, gripper released) can be added here later
without changing the adapter.

Observation signals read here use the wrapper-format keys documented in the
adapter module:
    state.gripper_qpos (2,) float
    state.end_effector_position_relative (3,) float
    state.base_position (3,) float
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

# Gripper qpos facts measured on PandaOmron (see README "RoboCasa Control
# Facts"): fully open ~ +/-0.036, empty closed ~ 0, holding an object
# ~ +/-0.03. Used only as a logged probe in v1, not as a decision rule.
_GRIPPER_OPEN_MAX = 0.036
_GRIPPER_HOLD_MIN = 0.015

# Lightweight keyword rules to route a subtask to the right criteria later.
# This is NOT the v0 skill mapper: no skill config is produced here, only a
# coarse label used to choose which probes to report.
_PLACE_KEYWORDS = (
    "place in", "place the", "places the", "put in", "put the",
    "puts the", "insert", "drop",
)
_PICK_KEYWORDS = ("pick up", "picks up", "pick the", "picks the", "grasp", "grab")
_OPEN_KEYWORDS = ("open the", "open door", "opens the")
_CLOSE_KEYWORDS = ("close the", "close door", "closes the")
_NAV_KEYWORDS = ("navigate to", "go to", "move towards", "moves towards", "walk to")


@dataclass
class SubtaskVerdict:
    """Outcome of judging one subtask after an adapter execution."""

    done: bool
    reason: str
    subtask_type: str = "unknown"
    probes: Dict[str, Any] = field(default_factory=dict)


def episode_success(env: Any, info: Optional[Dict[str, Any]] = None) -> bool:
    """Env-level success signal. Prefer `info["success"]`, then `_check_success`.

    The wrapped robocasa gym env publishes success in `info["success"]`;
    fall back to the underlying env method when the info dict has no key.
    """
    if info is not None:
        success = bool(info.get("success", False))
        if success:
            return True

    if hasattr(env, "_check_success"):
        try:
            return bool(env._check_success())
        except Exception:
            return False
    return False


def classify_subtask(instruction: str) -> str:
    """Coarse label: pick / place / navigate / door_open / door_close / unknown."""
    text = (instruction or "").lower()
    if any(k in text for k in _PLACE_KEYWORDS):
        return "place"
    if any(k in text for k in _PICK_KEYWORDS):
        return "pick"
    if any(k in text for k in _OPEN_KEYWORDS):
        return "door_open"
    if any(k in text for k in _CLOSE_KEYWORDS):
        return "door_close"
    if any(k in text for k in _NAV_KEYWORDS):
        return "navigate"
    return "unknown"


def _state_vec(obs: Dict[str, Any], key: str) -> Optional[np.ndarray]:
    value = obs.get(key)
    if value is None:
        return None
    return np.asarray(value, dtype=np.float32).ravel()


def probe_state(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Read lightweight proprio probes for logging; never raises on missing keys."""
    probes: Dict[str, Any] = {}

    gripper = _state_vec(obs, "state.gripper_qpos")
    if gripper is not None and gripper.size >= 2:
        probes["gripper_qpos"] = [float(gripper[0]), float(gripper[1])]
        probes["gripper_half_width"] = float(abs(gripper[0]))
        # Heuristic label, reported for diagnosis only.
        width = abs(gripper[0])
        if width >= _GRIPPER_HOLD_MIN and width <= _GRIPPER_OPEN_MAX:
            probes["gripper_state"] = "holding?"
        elif width < _GRIPPER_HOLD_MIN:
            probes["gripper_state"] = "closed"
        else:
            probes["gripper_state"] = "open"

    ee_pos = _state_vec(obs, "state.end_effector_position_relative")
    if ee_pos is not None and ee_pos.size >= 3:
        probes["ee_pos_relative"] = [float(x) for x in ee_pos[:3]]

    base_pos = _state_vec(obs, "state.base_position")
    if base_pos is not None and base_pos.size >= 3:
        probes["base_position"] = [float(x) for x in base_pos[:3]]

    return probes


def judge_subtask(
    env: Any,
    obs: Dict[str, Any],
    instruction: str,
    info: Optional[Dict[str, Any]] = None,
) -> SubtaskVerdict:
    """Judge the subtask just executed. v1: env success is the only decision."""
    subtask_type = classify_subtask(instruction)
    probes = probe_state(obs)
    done = episode_success(env, info)
    reason = "env success signal" if done else "env success signal false"
    return SubtaskVerdict(done=done, reason=reason, subtask_type=subtask_type, probes=probes)
