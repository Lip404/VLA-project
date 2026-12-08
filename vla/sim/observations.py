"""Reading things out of a RoboCasa observation dict.

The env is created through the robocasa gym wrapper (`gym.make("robocasa/...")`),
which emits GR00T-format keys such as `video.robot0_agentview_right` and
`annotation.human.task_description`. An env created through `create_env`
returns raw robocasa keys instead; the helpers here accept both so callers do
not each re-implement the lookup.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# The official task-description string the frozen policy is conditioned on.
LANGUAGE_KEY = "annotation.human.task_description"

AGENTVIEW_RIGHT_KEY = "video.robot0_agentview_right"
# Raw robocasa camera key, used when the env came from `create_env`.
RAW_AGENTVIEW_RIGHT_KEY = "robot0_agentview_right_image"


def read_task_instruction(
    obs: Dict[str, Any],
    fallback: Optional[str] = None,
    *,
    allow_generic_annotation: bool = True,
) -> Optional[str]:
    """Pick the robocasa task description string out of an observation.

    Looked up in order:
      1. a key naming both `annotation` and `task_description` (the wrapper's
         `annotation.human.task_description`);
      2. any key naming `task_description`, for older wrappers;
      3. any key naming `annotation`, only when `allow_generic_annotation`.
         This can return an unrelated annotation such as a task name, so
         tools that must never invent an instruction pass False.

    Returns `fallback` when nothing matches.
    """
    for key, value in obs.items():
        if isinstance(value, str) and "annotation" in key and "task_description" in key:
            return value
    for key, value in obs.items():
        if isinstance(value, str) and "task_description" in key:
            return value
    if allow_generic_annotation:
        for key, value in obs.items():
            if isinstance(value, str) and "annotation" in key:
                return value
    return fallback


def read_agentview_rgb(obs: Dict[str, Any]) -> Optional[np.ndarray]:
    """Latest right agent-view frame from either obs key convention."""
    if AGENTVIEW_RIGHT_KEY in obs:
        return np.asarray(obs[AGENTVIEW_RIGHT_KEY])
    if RAW_AGENTVIEW_RIGHT_KEY in obs:
        # Raw robocasa frames are rendered vertically flipped; reverse rows.
        return np.asarray(obs[RAW_AGENTVIEW_RIGHT_KEY])[::-1]
    return None
