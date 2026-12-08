"""Turn text into a list of subtask strings.

Two sources feed this: the planner's decoded output (a JSON array, sometimes
wrapped in a markdown fence) and dataset fields exported by earlier scripts
(JSON, Python reprs with single quotes, or plain numbered lines).
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any, List


def parse_subtask_list(raw: str) -> List[str]:
    """Extract the JSON array of subtask strings, tolerating fenced output."""
    text = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()

    start = text.find("[")
    if start < 0:
        return []
    depth = 0
    for idx in range(start, len(text)):
        char = text[idx]
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                try:
                    parsed = json.loads(text[start: idx + 1])
                except json.JSONDecodeError:
                    return []
                return [item.strip() for item in parsed if isinstance(item, str)]
    return []


def parse_subtasks_field(value: Any) -> List[str]:
    """Read a subtask list out of a dataset field of unknown format."""
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if not isinstance(value, str):
        return []
    text = value.strip()
    if not text:
        return []
    # the exporter writes Python reprs with single quotes ("['a', 'b']"), which
    # json.loads rejects; try both before falling back to bracket scanning
    loaded: Any = None
    try:
        loaded = json.loads(text)
    except json.JSONDecodeError:
        try:
            loaded = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            loaded = None
    if isinstance(loaded, list):
        return [str(item).strip() for item in loaded if str(item).strip()]
    parsed = parse_subtask_list(text)
    if parsed:
        return parsed
    return [line.strip("-*0123456789. ").strip() for line in text.splitlines()
            if line.strip("-*0123456789. ").strip()]
