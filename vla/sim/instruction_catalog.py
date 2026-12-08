"""The 18 official atomic_seen instructions the frozen GR00T checkpoint knows.

`configs/atomic_instruction_catalog.json` holds, per task, the official
task-description string the checkpoint was conditioned on, captured on the card
by `scripts/sim/capture_atomic_instruction_catalog.py`. Matching a free-form
instruction against it tells us whether System-1 has any chance of executing it.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Optional

from vla.paths import atomic_instruction_catalog


def load_instruction_catalog(path: Optional[str] = None) -> Dict[str, str]:
    """Return task_name -> canonical_instruction for the filled catalog entries.

    A missing or partially filled catalog is not an error: alignment reporting
    simply degrades to "unknown". This keeps the loop runnable before the
    on-card capture has been done.
    """
    path = path or atomic_instruction_catalog()
    if not os.path.exists(path):
        print(f"[catalog] not found at {path}; alignment check disabled")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            catalog = json.load(f)
    except Exception as exc:  # noqa: BLE001
        print(f"[catalog] unreadable ({type(exc).__name__}: {exc}); alignment check disabled")
        return {}

    filled = {
        entry["task_name"]: entry["canonical_instruction"]
        for entry in catalog.get("atomic_seen", [])
        if entry.get("canonical_instruction")
    }
    print(f"[catalog] {len(filled)} canonical instruction(s) loaded from {path}")
    return filled


def normalize_sentence(text: str) -> str:
    """Lowercase, strip, collapse whitespace, drop trailing punctuation."""
    sentence = " ".join(str(text or "").lower().strip().split())
    return sentence.rstrip(" .,;:!?")


def match_catalog_task(instruction: str, catalog: Dict[str, str]) -> Optional[str]:
    """Return the task_name whose official phrasing equals this instruction."""
    target = normalize_sentence(instruction)
    for task_name, canonical in catalog.items():
        if normalize_sentence(canonical) == target:
            return task_name
    return None
