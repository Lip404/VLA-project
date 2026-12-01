#!/usr/bin/env python3
"""Move extracted asset categories into the directories robocasa expects.

The HF zips and the upstream Box zips carry different wrapper levels, so after
`extract_assets.py` the fixture categories sit at `assets/<category>/` and the
object categories at `assets/objects/<category>/`, while robocasa resolves them
under `assets/fixtures/<category>/` and `assets/objects/lightwheel/<category>/`.

This script merges those stray directories into the right places. When a file
exists on both sides it is compared byte by byte: identical copies are dropped,
real differences are printed as `DIFFER conflict:` and left in place for review.

Run order: download_hf_data.py -> extract_assets.py -> arrange_assets.py.
Verify afterwards: `ls assets/fixtures/cabinets/cabinet_panels | wc -l` == 63.
"""

import filecmp
import os
import pathlib
import shutil

ASSETS = pathlib.Path(
    os.environ.get("ASSETS_DIR", "/root/robocasa/robocasa/models/assets")
)

FIXTURE_CATS = [
    "blenders", "cabinets", "coffee_machines", "dishwashers",
    "electric_kettles", "fridges", "handles", "hoods", "microwaves",
    "ovens", "sinks", "stand_mixers", "stoves", "stovetops",
    "toaster_ovens", "toasters", "windows",
]

# object directories that are already in their final place
OBJECT_KEEP = {"aigen_objs", "objaverse", "lightwheel"}


def merge_move(src_dir, dst_dir):
    """Recursively move src_dir into dst_dir, dropping identical duplicates."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in list(src_dir.iterdir()):
        target = dst_dir / item.name
        if target.exists():
            if item.is_dir() and target.is_dir():
                merge_move(item, target)
            elif filecmp.cmp(item, target, shallow=False):
                item.unlink()
            else:
                print("DIFFER conflict:", target)
        else:
            shutil.move(str(item), str(target))


def main():
    for category in FIXTURE_CATS:
        src = ASSETS / category
        if src.is_dir():
            merge_move(src, ASSETS / "fixtures" / category)
            shutil.rmtree(src)
            print("fixture merged:", category)

    objects = ASSETS / "objects"
    if objects.is_dir():
        for entry in sorted(objects.iterdir()):
            if entry.is_dir() and entry.name not in OBJECT_KEEP:
                merge_move(entry, objects / "lightwheel" / entry.name)
                shutil.rmtree(entry)
                print("object merged:", entry.name)

    print("arrange done", flush=True)


if __name__ == "__main__":
    main()
