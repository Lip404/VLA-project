"""Resolve weight locations across the two layouts this project has run on.

The environment moved from a rented matpool box to Colab, and the weights did
not keep the same shape:

    matpool   /root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/
              target_posttraining/atomic_seen/checkpoint-60000
    colab     /content/weights/gr00t_n15_atomic          (flattened, config.json on top)

Every script used to hardcode the first one. On Colab that fails with an
HFValidationError rather than a FileNotFoundError, because transformers treats
an unrecognised local path as a HuggingFace repo id — which is why the error
message talks about repo names instead of missing files.

Import the helpers instead of the paths. Both layouts are detected at runtime,
and VLA_WEIGHTS overrides the root when weights live somewhere else again.
"""

from __future__ import annotations

import os

# /content/weights is the Colab convention used by scripts/setup/restore_colab.sh.
# /root/weights is what the matpool box used.
WEIGHTS_ROOT = os.environ.get("VLA_WEIGHTS") or (
    "/content/weights" if os.path.isdir("/content/weights") else "/root/weights"
)


def gr00t_ckpt() -> str:
    """Directory holding config.json + the two safetensors shards for N1.5 atomic."""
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


if __name__ == "__main__":
    for name, path in (
        ("weights root", WEIGHTS_ROOT),
        ("gr00t ckpt", gr00t_ckpt()),
        ("system2 base", system2_base()),
        ("system2 lora", system2_lora()),
    ):
        mark = "ok " if os.path.exists(path) else "MISSING"
        print(f"{mark:8s} {name:12s} {path}")