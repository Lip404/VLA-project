"""Step 5: spot-check the first record of a jsonl dataset and open its first image.

Usage (from the project root):

    python scripts/data/05_inspect_dataset_sample.py --jsonl-path exported_frames/train.jsonl
"""

import argparse
import json

from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jsonl-path", default="exported_frames/train.jsonl")
    args = parser.parse_args()

    # Open and read all lines from the jsonl file
    with open(args.jsonl_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Print total number of episodes
    print(f"Total samples: {len(lines)}")
    # Test with the first sample
    sample = json.loads(lines[0])
    print("===== Information of the first sample =====")
    print(f"episode_id: {sample['episode_id']}")
    print(f"view: {sample['view_name']}")
    print(f"instruction: {sample['language_instruction']}")
    print(f"frame count: {len(sample['image_paths'])}")
    print(f"path of the first frame: {sample['image_paths'][0]}")

    # Load and preview the first image frame
    img = Image.open(sample["image_paths"][0])
    img.show()


if __name__ == "__main__":
    main()
