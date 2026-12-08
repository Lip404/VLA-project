"""Fold System-2's phase list into the one sentence System-1 can execute.

System-2 emits phase descriptions, not atomic task instructions:

    ["robot picks up cup", "robot moves towards cabinet",
     "robot places cup in cabinet"]

The frozen GR00T atomic policy needs a single imperative covering the whole
task, in the official robocasa phrasing it was trained on:

    "Pick the cup from the counter and place it in the cabinet."
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

_OBJECT_RE = re.compile(r"pick(?:s|ed)? up (?:the )?([a-z][a-z ]*)")
_PLACE_RE = re.compile(
    r"(?:place(?:s|d)?|put(?:s)?) (?:the )?[a-z][a-z ]* in (?:the )?([a-z][a-z ]*)"
)


def fold_to_atomic_instruction(subtasks: Iterable[str], fallback: str) -> str:
    """Collapse a phase list into one instruction GR00T can execute end to end.

    v1 semantics: this repo has a single atomic env (PickPlaceCounterToCabinet),
    so the phases are stages of one pick-and-place, not separate tasks. The
    phrase template follows the official robocasa annotation style, which is
    what the frozen policy was trained on.

    Returns `fallback` when no object and destination can be found.
    """
    obj: Optional[str] = None
    dest: Optional[str] = None
    for sentence in subtasks:
        low = " ".join(str(sentence).lower().split())
        match_obj = _OBJECT_RE.search(low)
        if match_obj and obj is None:
            obj = match_obj.group(1).strip()
        match_dest = _PLACE_RE.search(low)
        if match_dest:
            dest = match_dest.group(1).strip()

    if obj and dest:
        return f"Pick the {obj} from the counter and place it in the {dest}."
    return fallback
