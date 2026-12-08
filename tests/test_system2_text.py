"""System-2 text handling: prompt, JSON parsing, instruction folding, key remap.

These are the pieces that sit between the planner's raw output and what the
frozen System-1 policy executes, so a silent change here changes the robot.
"""

from __future__ import annotations

import pytest

from vla.system2.instruction_folding import fold_to_atomic_instruction
from vla.system2.lora_key_remap import remap_adapter_key
from vla.system2.prompts import SUBTASK_PROMPT_TEMPLATE, build_subtask_prompt
from vla.system2.subtask_parsing import parse_subtask_list, parse_subtasks_field

FALLBACK = "FALLBACK"


# ---------------------------------------------------------------- prompt
def test_prompt_is_byte_identical_to_the_training_prompt():
    # Literal copy of the training text. The hyphens are U+2011, not "-".
    expected = (
        "Given the scene image, finish this long‑horizon robot task: "
        "Pick the egg. Output the sub‑task list as a valid JSON array only."
    )
    assert build_subtask_prompt("Pick the egg") == expected
    assert "-" not in SUBTASK_PROMPT_TEMPLATE
    assert SUBTASK_PROMPT_TEMPLATE.count("‑") == 2


# ---------------------------------------------------------------- folding
@pytest.mark.parametrize("subtasks, expected", [
    (["robot picks up cup", "robot moves towards cabinet", "robot places cup in cabinet"],
     "Pick the cup from the counter and place it in the cabinet."),
    (["robot picks up the honey bottle", "robot places the honey bottle in the cabinet"],
     "Pick the honey bottle from the counter and place it in the cabinet."),
    (["Robot Picks Up The Egg", "Robot Puts The Egg In The Cabinet"],
     "Pick the egg from the counter and place it in the cabinet."),
    (["robot picked up green apple", "robot placed green apple in drawer"],
     "Pick the green apple from the counter and place it in the drawer."),
])
def test_fold_builds_the_official_sentence(subtasks, expected):
    assert fold_to_atomic_instruction(subtasks, FALLBACK) == expected


@pytest.mark.parametrize("subtasks", [
    [],
    ["robot picks up cup"],                       # object but no destination
    ["robot places cup in cabinet"],              # destination but no pick-up
    ["robot approaches bottle", "robot grasps bottle"],
])
def test_fold_falls_back_when_object_or_destination_is_missing(subtasks):
    assert fold_to_atomic_instruction(subtasks, FALLBACK) == FALLBACK


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize("raw, expected", [
    ('["robot picks up cup", "robot places cup in cabinet"]',
     ["robot picks up cup", "robot places cup in cabinet"]),
    ('```json\n["a", "b"]\n```', ["a", "b"]),
    ('```["fenced no lang"]```', ["fenced no lang"]),
    ('Sure! Here you go: ["x y", " z "] thanks', ["x y", "z"]),
    ('[1, "ok", null]', ["ok"]),                  # non-strings are dropped
    ('no list here', []),
    ('["unterminated", ', []),
    ('', []),
])
def test_parse_subtask_list(raw, expected):
    assert parse_subtask_list(raw) == expected


@pytest.mark.parametrize("value, expected", [
    (["a", " b ", ""], ["a", "b"]),
    ("['a', 'b']", ["a", "b"]),                   # python repr with single quotes
    ('["a", "b"]', ["a", "b"]),
    ("1. pick it\n2. place it", ["pick it", "place it"]),
    ("", []),
    (None, []),
    (5, []),
])
def test_parse_subtasks_field(value, expected):
    assert parse_subtasks_field(value) == expected


# ---------------------------------------------------------------- key remap
@pytest.mark.parametrize("key, expected", [
    ("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
     "base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight"),
    ("base_model.model.model.language_model.layers.27.mlp.down_proj.lora_B.weight",
     "base_model.model.model.layers.27.mlp.down_proj.lora_B.default.weight"),
    ("base_model.model.model.visual.blocks.0.attn.qkv.weight",   # not a LoRA tensor
     "base_model.model.model.visual.blocks.0.attn.qkv.weight"),
])
def test_remap_adapter_key(key, expected):
    assert remap_adapter_key(key) == expected
