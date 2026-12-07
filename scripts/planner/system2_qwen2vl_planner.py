"""System2 planner on the real checkpoint: Qwen2-VL-2B + the subtask LoRA.

Why this module exists
----------------------
1. Key remap. The adapter was trained with transformers 5.x + peft 0.21.2 and
   is loaded here on transformers 4.51.3 + peft 0.17.0. Saved tensor names
   differ in two systematic ways:

       checkpoint  base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight
       4.51.3      base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight

   `PeftModel.from_pretrained` therefore loads nothing (it warns "Found missing
   adapter keys" and leaves the adapter at its random init, so the model looks
   like it ignored the fine-tune). `set_peft_model_state_dict` also rejects the
   remapped dict on this peft version, so the tensors are copied directly.

2. Prompt fidelity. Training used exactly one user turn, one image, no system
   prompt:

       Given the scene image, finish this long-horizon robot task: {instruction}.
       Output the sub-task list as a valid JSON array only.

   Any other prompt is out of distribution for this adapter.

The two hyphens in that sentence are U+2011 (non-breaking hyphen), as in the
training script; they are written as escapes here so the file survives copying.

Output contract
---------------
`plan()` returns the raw decoded string plus `list[str]`, e.g.

    ["robot picks up cup", "robot moves towards cabinet",
     "robot places cup in cabinet"]

Those are phase descriptions, not atomic task instructions. System1 (the frozen
GR00T atomic policy) needs a single imperative covering the whole task, so
`fold_to_atomic_instruction()` turns the phase list into one sentence such as
"Pick the cup from the counter and place it in the cabinet."
"""

from __future__ import annotations

import json
import re
from typing import Iterable, List, Optional, Tuple

import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
from peft import PeftModel

from scripts.paths import system2_base, system2_lora

PROMPT_TEMPLATE = (
    "Given the scene image, finish this long\u2011horizon robot task: {instruction}. "
    "Output the sub\u2011task list as a valid JSON array only."
)


def _remap_key(key: str) -> str:
    """Translate a transformers-5.x / peft-0.21 tensor name into 4.51.3 naming."""
    key = key.replace("model.language_model.layers", "model.layers")
    return re.sub(r"(lora_[AB])\.weight$", r"\1.default.weight", key)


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


_OBJECT_RE = re.compile(r"pick(?:s|ed)? up (?:the )?([a-z][a-z ]*)")
_PLACE_RE = re.compile(r"(?:place(?:s|d)?|put(?:s)?) (?:the )?[a-z][a-z ]* in (?:the )?([a-z][a-z ]*)")


def fold_to_atomic_instruction(subtasks: Iterable[str], fallback: str) -> str:
    """Collapse a phase list into one instruction GR00T can execute end to end.

    v1 semantics: this repo has a single atomic env (PickPlaceCounterToCabinet),
    so the phases are stages of one pick-and-place, not separate tasks. The
    phrase template follows the official robocasa annotation style, which is
    what the frozen policy was trained on.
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


class System2Qwen2VLPlanner:
    """Qwen2-VL-2B + subtask LoRA, ready to plan on a single sim frame."""

    def __init__(
        self,
        base_model: str = system2_base(),
        lora_path: Optional[str] = system2_lora(),
        device: str = "cuda",
    ) -> None:
        self.processor = AutoProcessor.from_pretrained(base_model)
        # float32 matches the training script; bf16 also runs but drifts slightly.
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_model,
            torch_dtype=torch.float32,
            device_map={"": device},
            attn_implementation="eager",
        )
        self.copied = 0
        if lora_path:
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            self.copied = self._load_adapter(lora_path)
            print(f"[system2] adapter tensors copied: {self.copied}")

    def _load_adapter(self, lora_path: str) -> int:
        state = load_file(f"{lora_path}/adapter_model.safetensors")
        remapped = {_remap_key(k): v for k, v in state.items()}
        copied = 0
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if name in remapped:
                    param.copy_(remapped[name].to(param.dtype))
                    copied += 1
        return copied

    @property
    def device(self):
        return next(self.model.parameters()).device

    def plan(self, image: Image.Image, instruction: str,
             max_new_tokens: int = 256) -> Tuple[str, List[str]]:
        """Return (raw decoded text, parsed subtask list)."""
        prompt = PROMPT_TEMPLATE.format(instruction=instruction)
        messages = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ]}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt"
                                ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False)
        generated = output[0][inputs["input_ids"].shape[-1]:]
        raw = self.processor.decode(generated, skip_special_tokens=True)
        return raw, parse_subtask_list(raw)
