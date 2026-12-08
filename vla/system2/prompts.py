"""The System-2 planner prompt: one definition, shared by training and inference.

Training used exactly one user turn, one image and no system prompt, with this
text. Any other wording is out of distribution for the adapter, so
`scripts/train/train_system2_planner_lora.py` and the runtime planner both build
their prompt from `build_subtask_prompt` rather than keeping their own copy.

The two hyphens in "long-horizon" and "sub-task" are U+2011 (non-breaking
hyphen), as in the training data. They are written as escapes so the file
survives copying and editors that normalise punctuation.
"""

from __future__ import annotations

SUBTASK_PROMPT_TEMPLATE = (
    "Given the scene image, finish this long‑horizon robot task: {instruction}. "
    "Output the sub‑task list as a valid JSON array only."
)


def build_subtask_prompt(instruction: str) -> str:
    """Fill the template with the high-level task instruction."""
    return SUBTASK_PROMPT_TEMPLATE.format(instruction=instruction)
