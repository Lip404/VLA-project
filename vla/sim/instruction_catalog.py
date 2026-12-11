"""Official RoboCasa atomic-task instructions.

Two sources live here. The catalog holds the 18 atomic_seen sentences the
frozen 18-task checkpoint knows, captured from live envs. The templates hold
the instruction pattern of all 65 atomic tasks, read from robocasa's source;
they are what a structured planner fills (task + object name -> the official
sentence), whichever checkpoint runs.

Catalog details:

`configs/atomic_instruction_catalog.json` holds, per task, the official
task-description string the checkpoint was conditioned on, captured on the card
by `scripts/sim/capture_atomic_instruction_catalog.py`. Matching a free-form
instruction against it tells us whether System-1 has any chance of executing it.
"""

from __future__ import annotations

import json
import os
import re
from typing import Dict, List, Optional

from vla.paths import atomic_instruction_catalog, atomic_instruction_templates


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


# ------------------------------------------------------------ 65-task templates
_PLACEHOLDER = re.compile(r"\{([^{}]*)\}")


def load_instruction_templates(path: Optional[str] = None) -> Dict[str, List[str]]:
    """task_name -> official instruction template(s) for all 65 atomic tasks.

    Built statically from robocasa's source by
    `scripts/sim/extract_atomic_instruction_templates.py`. Placeholders keep the
    f-string expression, e.g. `{obj_lang}` or `{self.drawer_side}`.
    """
    path = path or atomic_instruction_templates()
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {entry["task_name"]: list(entry["templates"]) for entry in data["tasks"]}


def template_placeholders(template: str) -> List[str]:
    """`"Pick the {obj_lang} from ..."` -> `["obj_lang"]`."""
    return _PLACEHOLDER.findall(template)


def fill_template(template: str, values: Dict[str, str]) -> str:
    """Substitute every placeholder; a missing value raises KeyError.

    Keys are the placeholder expressions as written in the template, so
    `{self.drawer_side}` is filled by `values["self.drawer_side"]`.
    """
    missing = [p for p in template_placeholders(template) if p not in values]
    if missing:
        raise KeyError(f"no value for placeholder(s) {missing} in {template!r}")
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def template_regex(template: str) -> "re.Pattern[str]":
    """Regex matching any sentence this template can produce (case-insensitive)."""
    parts = _PLACEHOLDER.split(template)[::2]
    return re.compile("^" + "(.+?)".join(re.escape(p) for p in parts) + "$", re.IGNORECASE)


def match_template_task(instruction: str, templates: Dict[str, List[str]]) -> Optional[str]:
    """Name of the first atomic task whose template can produce this sentence.

    Several tasks share a template (e.g. CoffeeSetupMug and CoffeeServeMug), so
    a match identifies the wording, not always a unique task.
    """
    sentence = " ".join(str(instruction or "").split())
    for task_name, task_templates in templates.items():
        if any(template_regex(t).match(sentence) for t in task_templates):
            return task_name
    return None
