"""Step 4: filter and split the annotated episodes into train / validation jsonl.

Reads exported_frames/train_episode_with_subtask_list.jsonl (step 3) and writes
dataset_subtask_train.jsonl / dataset_subtask_val.jsonl next to it
(seed 42, 10 percent of the episodes for validation; both camera views of an
episode always land on the same side).

Usage (from the project root):

    python scripts/data/04_split_train_val.py
"""

import argparse
import random
from pathlib import Path

from vla.data.jsonl_io import read_jsonl, write_jsonl

# ========== Configuration ==========
SEED = 42
VAL_RATIO = 0.1
# Relative image paths in the jsonl are resolved against the project root,
# which is the directory this script is run from. Set by main().
root = Path(".")
# Required keys matching raw jsonl
REQUIRED_KEYS = {"image_paths", "language_instruction", "subtask_list"}
MIN_SUBTASK_COUNT = 2
# ===================================


def clean_subtask_text(text: str) -> str:
    """Strip whitespace and remove useless explanatory prefix/suffix for subtask string."""
    text = text.strip()
    return text


def filter_and_clean_samples(raw_list):
    """
    Apply all filtering rules:
    1. Check all required keys exist
    2. subtask_list must be list type
    3. Clean each subtask string, drop empty subtask
    4. Keep samples with at least MIN_SUBTASK_COUNT valid subtasks
    5. Check image file exists (support relative path based on project root)
    6. Deduplicate by (language_instruction, image path) pair
    """
    valid_samples = []
    seen_pairs = set()

    for item in raw_list:
        if not REQUIRED_KEYS.issubset(item.keys()):
            continue

        img_str = item["image_paths"]
        instruction = item["language_instruction"].strip()
        subtask_list = item["subtask_list"]

        if not isinstance(subtask_list, list):
            continue
        if not instruction:
            continue

        cleaned_subtasks = []
        for st in subtask_list:
            if isinstance(st, str):
                c_st = clean_subtask_text(st)
                if c_st:
                    cleaned_subtasks.append(c_st)
        if len(cleaned_subtasks) < MIN_SUBTASK_COUNT:
            continue

        # image_paths may be a list, take the first one
        if isinstance(img_str, list):
            img_str = img_str[0]
        img_path = Path(img_str)
        if not img_path.is_absolute():
            img_path = root / img_path

        if not img_path.exists():
            continue

        dedup_key = (instruction, str(img_path))
        if dedup_key in seen_pairs:
            continue
        seen_pairs.add(dedup_key)

        # Add alias keys for training dataloader compatibility
        item["instruction"] = instruction
        item["image"] = img_str
        item["subtask_list"] = cleaned_subtasks
        valid_samples.append(item)
    return valid_samples


def _episode_key(sample) -> str:
    """Rows from the same episode share this key (one row per camera view)."""
    return str(sample.get("episode_id") or sample.get("image"))


def split_by_episode(samples, val_ratio: float, seed: int):
    """Split whole episodes, never rows.

    Step 3 writes one row per camera view, so the left and right views of one
    episode are two rows. Shuffling rows put 33 of the 50 v1 validation
    episodes' other view in the training set; their near-identical frames made
    the validation score optimistic. Here the episode ids are shuffled and
    every row follows its episode.
    """
    episodes = sorted({_episode_key(s) for s in samples})
    random.Random(seed).shuffle(episodes)
    n_val = max(1, round(len(episodes) * val_ratio)) if episodes else 0
    val_ids = set(episodes[:n_val])
    train = [s for s in samples if _episode_key(s) not in val_ids]
    val = [s for s in samples if _episode_key(s) in val_ids]
    return train, val


def main():
    global root
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--project-root", type=Path, default=Path("."),
                        help="base for relative image paths; also holds exported_frames/")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="defaults to <project-root>/exported_frames")
    args = parser.parse_args()
    root = args.project_root
    data_dir = args.data_dir or root / "exported_frames"
    input_raw = data_dir / "train_episode_with_subtask_list.jsonl"
    train_out = data_dir / "dataset_subtask_train.jsonl"
    val_out = data_dir / "dataset_subtask_val.jsonl"

    random.seed(SEED)
    raw_samples = read_jsonl(input_raw)
    print(f"Total raw samples loaded: {len(raw_samples)}")

    filtered_samples = filter_and_clean_samples(raw_samples)
    print(f"Valid samples after filtering: {len(filtered_samples)}")

    train_set, val_set = split_by_episode(filtered_samples, VAL_RATIO, SEED)
    print(f"Episodes: {len({_episode_key(s) for s in train_set})} train, "
          f"{len({_episode_key(s) for s in val_set})} val (no episode in both)")

    write_jsonl(train_out, train_set)
    write_jsonl(val_out, val_set)

    print(f"Train set saved: {len(train_set)} samples -> {train_out}")
    print(f"Val set saved:   {len(val_set)} samples -> {val_out}")


if __name__ == "__main__":
    main()
