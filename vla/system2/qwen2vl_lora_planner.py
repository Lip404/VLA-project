"""System-2 planner on the real checkpoint: Qwen2-VL-2B + the subtask LoRA.

`plan()` returns the raw decoded string plus a `list[str]`, e.g.

    ["robot picks up cup", "robot moves towards cabinet",
     "robot places cup in cabinet"]

Those are phase descriptions, not atomic task instructions. Use
`vla.system2.instruction_folding.fold_to_atomic_instruction` to turn them into
the single sentence System-1 executes.

Two details keep this faithful to training:

* Key remap. The adapter's tensor names need translating before they load; see
  `vla.system2.lora_key_remap`.
* Prompt fidelity. The prompt must match training exactly; see
  `vla.system2.prompts`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from PIL import Image
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

from vla.paths import system2_base, system2_lora
from vla.system2.lora_key_remap import remap_adapter_key
from vla.system2.prompts import build_subtask_prompt
from vla.system2.subtask_parsing import parse_subtask_list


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
        remapped = {remap_adapter_key(k): v for k, v in state.items()}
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
        prompt = build_subtask_prompt(instruction)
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
