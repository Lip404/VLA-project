"""Where things live: the repo root, the weights, and the config files.

Weights have run on two layouts, and the environment moved from a rented
matpool box to Colab without keeping the same shape:

    matpool   /root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/
              target_posttraining/atomic_seen/checkpoint-60000
    colab     /content/weights/gr00t_n15_atomic          (flattened, config.json on top)

Every script used to hardcode the first one. On Colab that fails with an
HFValidationError rather than a FileNotFoundError, because transformers treats
an unrecognised local path as a HuggingFace repo id, which is why the error
message talks about repo names instead of missing files.

Use the helpers below instead of writing paths. Both layouts are detected at
runtime. Two environment variables override the detection:

    VLA_WEIGHTS   root directory that holds all weights
    GR00T_CKPT    the GR00T checkpoint directory itself

Run `python -m vla.paths` to print what was resolved and whether it exists.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# /content/weights is the Colab convention used by scripts/setup/restore_colab.sh.
# /root/weights is what the matpool box used.
WEIGHTS_ROOT = os.environ.get("VLA_WEIGHTS") or (
    "/content/weights" if os.path.isdir("/content/weights") else "/root/weights"
)


def gr00t_ckpt() -> str:
    """Directory holding config.json + the two safetensors shards for N1.5 atomic."""
    override = os.environ.get("GR00T_CKPT")
    if override:
        return override
    flat = os.path.join(WEIGHTS_ROOT, "gr00t_n15_atomic")
    if os.path.isfile(os.path.join(flat, "config.json")):
        return flat
    # The nested layout has the checkpoint five levels down.
    return os.path.join(
        flat,
        "gr00t_n1-5/foundation_model_learning/target_posttraining/"
        "atomic_seen/checkpoint-60000",
    )


def system2_base() -> str:
    """Qwen2-VL-2B-Instruct, the frozen backbone the System-2 LoRA sits on."""
    return os.path.join(WEIGHTS_ROOT, "Qwen2-VL-2B-Instruct")


def system2_lora() -> str:
    """The self-trained adapter. Has no public copy; lives on Drive."""
    return os.path.join(WEIGHTS_ROOT, "system2_subtask_lora")


def atomic_instruction_catalog() -> str:
    """The 18 official atomic_seen task phrasings, independent of the cwd."""
    return str(REPO_ROOT / "configs" / "atomic_instruction_catalog.json")


if __name__ == "__main__":
    for name, path in (
        ("weights root", WEIGHTS_ROOT),
        ("gr00t ckpt", gr00t_ckpt()),
        ("system2 base", system2_base()),
        ("system2 lora", system2_lora()),
        ("catalog", atomic_instruction_catalog()),
    ):
        mark = "ok     " if os.path.exists(path) else "MISSING"
        print(f"{mark} {name:<13} {path}")
