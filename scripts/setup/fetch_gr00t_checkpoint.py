"""Download one RoboCasa365 GR00T checkpoint listed in `vla.paths.GR00T_CHECKPOINTS`.

The checkpoint is copied flat into <weights root>/gr00t/<name> (config.json on
top), which is where `vla.paths.gr00t_ckpt(name)` looks. The optimizer state is
skipped. After the copy the script prints the embodiment tags and modality keys
recorded in experiment_cfg/metadata.json, so an unverified registry entry can
be checked before any result is trusted.

`atomic_seen` is not handled here: restore_colab.sh already fetches it into its
historical location.

Usage (GPU box or Colab, any directory):

    python scripts/setup/fetch_gr00t_checkpoint.py --name lifelong_phase1
    python scripts/setup/fetch_gr00t_checkpoint.py --name lifelong_phase2 --list-only
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vla.paths import GR00T_CHECKPOINTS, WEIGHTS_ROOT, gr00t_checkpoint, gr00t_ckpt  # noqa: E402

REPO_ID = "robocasa/robocasa365_checkpoints"


def resolve_subdir(files, pattern: str) -> str:
    """Turn `.../phase2/checkpoint-*` into the one folder that exists in the repo."""
    if "*" not in pattern:
        return pattern
    parent = pattern.rsplit("/", 1)[0]
    found = sorted({f[len(parent) + 1:].split("/", 1)[0] for f in files
                    if f.startswith(parent + "/")
                    and fnmatch.fnmatch(f[len(parent) + 1:].split("/", 1)[0], "checkpoint-*")})
    if len(found) != 1:
        raise SystemExit(f"expected one checkpoint folder under {parent}, found {found}")
    return f"{parent}/{found[0]}"


def summarize_metadata(ckpt_dir: str) -> None:
    meta_path = os.path.join(ckpt_dir, "experiment_cfg", "metadata.json")
    if not os.path.exists(meta_path):
        print(f"[meta] no {meta_path}")
        return
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    print(f"[meta] embodiment tags: {sorted(meta)}")
    for tag, body in meta.items():
        modalities = body.get("modalities", {}) if isinstance(body, dict) else {}
        for kind in ("video", "state", "action"):
            keys = sorted(modalities.get(kind, {}))
            if keys:
                print(f"[meta] {tag}.{kind}: {keys}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True,
                    choices=sorted(n for n in GR00T_CHECKPOINTS if n != "atomic_seen"))
    ap.add_argument("--list-only", action="store_true",
                    help="resolve and print the remote folder, download nothing")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    entry = gr00t_checkpoint(args.name)
    files = HfApi().list_repo_files(REPO_ID)
    subdir = resolve_subdir(files, entry.hf_subdir)
    n_files = sum(1 for f in files if f.startswith(subdir + "/"))
    print(f"[remote] {REPO_ID}/{subdir} ({n_files} files)")
    if args.list_only:
        return

    dst = gr00t_ckpt(args.name)
    if os.path.isfile(os.path.join(dst, "config.json")):
        print(f"[local] already present: {dst}")
    else:
        staging = os.path.join(WEIGHTS_ROOT, ".hf_staging")
        snapshot_download(REPO_ID, local_dir=staging, allow_patterns=[f"{subdir}/*"],
                          ignore_patterns=["*optimizer.pt", "*/evals*/*"])
        shutil.rmtree(dst, ignore_errors=True)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        # Move, not copy: staging sits on the same volume, so a copy would
        # need the checkpoint's size twice (it hit the quota on a 70 GB
        # Runpod network volume). A rename costs no extra space.
        shutil.move(os.path.join(staging, subdir), dst)
        shutil.rmtree(staging, ignore_errors=True)
        print(f"[local] -> {dst}")
    print(f"[registry] expected embodiment={entry.embodiment_tag} "
          f"data_config={entry.data_config} verified={entry.verified}")
    summarize_metadata(dst)


if __name__ == "__main__":
    main()
