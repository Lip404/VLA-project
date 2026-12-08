"""Cheap diagnostics recorded in evaluation traces.

None of this decides whether an episode succeeded; that is
`vla.sim.success.episode_success`. These helpers only label what happened so a
trace can be read later without re-running the simulator.

Observation signals read here use the wrapper-format keys:
    state.gripper_qpos (2,) float
    state.end_effector_position_relative (3,) float
    state.base_position (3,) float
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# Gripper qpos facts measured on PandaOmron (see docs/robocasa_control_facts.md):
# fully open ~ +/-0.036, empty closed ~ 0, holding an object ~ +/-0.03. Used only
# as a logged probe, not as a decision rule.
_GRIPPER_OPEN_MAX = 0.036
_GRIPPER_HOLD_MIN = 0.015

# Lightweight keyword rules that give an instruction a coarse label.
_PLACE_KEYWORDS = (
    "place in", "place the", "places the", "put in", "put the",
    "puts the", "insert", "drop",
)
_PICK_KEYWORDS = ("pick up", "picks up", "pick the", "picks the", "grasp", "grab")
_OPEN_KEYWORDS = ("open the", "open door", "opens the")
_CLOSE_KEYWORDS = ("close the", "close door", "closes the")
_NAV_KEYWORDS = ("navigate to", "go to", "move towards", "moves towards", "walk to")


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
