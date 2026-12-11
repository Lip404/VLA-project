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

Several GR00T checkpoints are in use (the 18-task atomic one, the composite and
lifelong-learning ones used as baselines). `GR00T_CHECKPOINTS` lists them with
where they come from on HuggingFace and how to drive them; `gr00t_ckpt(name)`
finds one on disk.

Use the helpers below instead of writing paths. Both atomic layouts are
detected at runtime. Two environment variables override the detection:

    VLA_WEIGHTS   root directory that holds all weights
    GR00T_CKPT    the GR00T checkpoint directory itself

Run `python -m vla.paths` to print what was resolved and whether it exists.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

REPO_ROOT = Path(__file__).resolve().parents[1]

# /content/weights is the Colab convention used by scripts/setup/restore_colab.sh.
# /root/weights is what the matpool box used.
WEIGHTS_ROOT = os.environ.get("VLA_WEIGHTS") or (
    "/content/weights" if os.path.isdir("/content/weights") else "/root/weights"
)


@dataclass(frozen=True)
class Gr00tCheckpoint:
    """One RoboCasa365 GR00T N1.5 checkpoint and how to drive it.

    `hf_subdir` is the folder inside the HF repo `robocasa/robocasa365_checkpoints`;
    a trailing `checkpoint-*` means "the only checkpoint folder in there", for
    releases whose step count is not known in advance. `verified` is True only
    for checkpoints this repo has actually run: for the others the embodiment
    and data config are the expected values and must be confirmed against the
    checkpoint's experiment_cfg/metadata.json (`scripts/setup/fetch_gr00t_checkpoint.py`
    prints it) before trusting a result.
    """

    name: str
    hf_subdir: str
    trained_on: str
    eval_split: str  # kitchens the checkpoint is normally evaluated in
    embodiment_tag: str = "new_embodiment"
    data_config: str = "panda_omron"
    verified: bool = False


_FML = "gr00t_n1-5/foundation_model_learning"
_LL = "gr00t_n1-5/lifelong_learning"
GR00T_CHECKPOINTS: Dict[str, Gr00tCheckpoint] = {c.name: c for c in (
    Gr00tCheckpoint("atomic_seen", f"{_FML}/target_posttraining/atomic_seen/checkpoint-60000",
                    "pretraining + target-kitchen data of the 18 atomic_seen tasks", "target",
                    verified=True),
    Gr00tCheckpoint("composite_seen",
                    f"{_FML}/target_posttraining/composite_seen/checkpoint-60000",
                    "pretraining + target-kitchen data of the 16 composite_seen tasks", "target",
                    verified=True),
    Gr00tCheckpoint("pretraining", f"{_FML}/pretraining/checkpoint-80000",
                    "pretraining data only (pretrain kitchens)", "pretrain"),
    Gr00tCheckpoint("multitask", "gr00t_n1-5/multitask_learning/checkpoint-120000",
                    "Human300: 65 atomic + 235 composite tasks, pretrain kitchens; the "
                    "leaderboard's GR00T N1.5 entry", "pretrain"),
    Gr00tCheckpoint("lifelong_phase1", f"{_LL}/phase1/checkpoint-100000",
                    "the 65 atomic tasks, pretrain kitchens", "pretrain"),
    Gr00tCheckpoint("lifelong_phase2", f"{_LL}/phase2/checkpoint-*",
                    "phase 1 + 20 composite tasks of 2-3 stages", "pretrain"),
    Gr00tCheckpoint("lifelong_phase3", f"{_LL}/phase3/checkpoint-*",
                    "phase 2 + 20 composite tasks of 4-5 stages", "pretrain"),
    Gr00tCheckpoint("lifelong_phase4", f"{_LL}/phase4/checkpoint-*",
                    "phase 3 + 20 composite tasks of 6+ stages", "pretrain"),
)}

# Checkpoints other than atomic_seen are fetched flat into WEIGHTS_ROOT/gr00t/<name>.
GR00T_DIR = "gr00t"


def gr00t_checkpoint(name: str) -> Gr00tCheckpoint:
    """Registry entry by name; raises with the valid names listed."""
    if name not in GR00T_CHECKPOINTS:
        raise KeyError(f"unknown GR00T checkpoint {name!r}; known: {sorted(GR00T_CHECKPOINTS)}")
    return GR00T_CHECKPOINTS[name]


def gr00t_ckpt(name: str = "atomic_seen") -> str:
    """Local directory of a GR00T checkpoint (config.json + safetensors shards).

    `$GR00T_CKPT` overrides everything. `atomic_seen` keeps its historical
    location (weights/gr00t_n15_atomic, flat or nested); the others live in
    weights/gr00t/<name>, as written by scripts/setup/fetch_gr00t_checkpoint.py.
    """
    override = os.environ.get("GR00T_CKPT")
    if override:
        return override
    gr00t_checkpoint(name)  # validate the name
    if name != "atomic_seen":
        return os.path.join(WEIGHTS_ROOT, GR00T_DIR, name)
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


def atomic_instruction_templates() -> str:
    """Instruction templates of all 65 atomic tasks, extracted from robocasa's source."""
    return str(REPO_ROOT / "configs" / "atomic_instruction_templates.json")


if __name__ == "__main__":
    for name, path in (
        ("weights root", WEIGHTS_ROOT),
        ("gr00t ckpt", gr00t_ckpt()),
        ("system2 base", system2_base()),
        ("system2 lora", system2_lora()),
        ("catalog", atomic_instruction_catalog()),
        ("templates", atomic_instruction_templates()),
    ):
        mark = "ok     " if os.path.exists(path) else "MISSING"
        print(f"{mark} {name:<13} {path}")
    if not os.environ.get("GR00T_CKPT"):
        for ckpt in GR00T_CHECKPOINTS.values():
            path = gr00t_ckpt(ckpt.name)
            mark = "ok     " if os.path.exists(os.path.join(path, "config.json")) else "absent "
            print(f"{mark} gr00t:{ckpt.name:<16} {path}")
