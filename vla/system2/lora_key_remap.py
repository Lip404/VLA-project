"""Translate LoRA tensor names between transformers/peft versions.

The adapter was trained with transformers 5.x + peft 0.21.2 and is loaded here
on transformers 4.51.3 + peft 0.17.0. Saved tensor names differ in two
systematic ways:

    checkpoint  base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight
    4.51.3      base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight

`PeftModel.from_pretrained` therefore loads nothing (it warns "Found missing
adapter keys" and leaves the adapter at its random init, so the model looks like
it ignored the fine-tune). `set_peft_model_state_dict` also rejects the remapped
dict on this peft version, so the planner copies the tensors directly.
"""

from __future__ import annotations

import re


def remap_adapter_key(key: str) -> str:
    """Translate a transformers-5.x / peft-0.21 tensor name into 4.51.3 naming."""
    key = key.replace("model.language_model.layers", "model.layers")
    return re.sub(r"(lora_[AB])\.weight$", r"\1.default.weight", key)
