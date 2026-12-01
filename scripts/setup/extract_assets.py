#!/usr/bin/env python3
"""Unpack the five big asset zips plus every lightwheel category zip.

Deliberately has NO "already extracted, skip" guard.

Earlier versions skipped a zip whenever its target directory was non-empty.
Because `fixtures.zip` and the 17 lightwheel fixture zips extract *into existing*
directories (`fixtures/`, `fixtures/cabinets/`, ...), they were swallowed
whole and `assets/fixtures/cabinets/cabinet_panels` ended up with 12 entries
instead of 63. Extraction here always overwrites, then `arrange_assets.py`
fixes the directory layout.

Expected layout after this script, before arranging:

    assets/textures/
    assets/generative_textures/
    assets/fixtures/            plus stray assets/<fixture category>/
    assets/objects/objaverse/
    assets/objects/aigen_objs/
    assets/objects/lightwheel/  plus stray assets/objects/<object category>/
"""

import os
import pathlib
import zipfile

ASSETS = pathlib.Path(
    os.environ.get("ASSETS_DIR", "/root/robocasa/robocasa/models/assets")
)
DOWNLOADS = ASSETS / "_downloads"

# zip name -> directory under ASSETS that the zip is meant to populate
ROOT_MAP = [
    ("textures.zip", "textures"),
    ("generative_textures.zip", "generative_textures"),
    ("fixtures.zip", "fixtures"),
    ("objaverse.zip", "objects/objaverse"),
    ("aigen_objs.zip", "objects/aigen_objs"),
]


def top_level_entries(zip_path):
    """Top-level names inside a zip, so a single wrapper folder is detected."""
    tops = set()
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            name = name.rstrip("/")
            if name:
                tops.add(name.split("/")[0])
    return tops


def extract(zip_path, target_dir, expected_top):
    """Extract, dropping one wrapper level when the zip has exactly one."""
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        if top_level_entries(zip_path) == {expected_top}:
            archive.extractall(target_dir.parent)
        else:
            archive.extractall(target_dir)


def main():
    for zip_name, subdir in ROOT_MAP:
        print("root", zip_name, flush=True)
        extract(DOWNLOADS / zip_name, ASSETS / subdir, subdir.split("/")[-1])

    for zip_path in sorted((DOWNLOADS / "fixtures_lightwheel").glob("*.zip")):
        print("fixture", zip_path.name, flush=True)
        extract(zip_path, ASSETS / "fixtures", zip_path.stem)

    for zip_path in sorted((DOWNLOADS / "objects_lightwheel").glob("*.zip")):
        print("object", zip_path.name, flush=True)
        extract(zip_path, ASSETS / "objects/lightwheel", zip_path.stem)

    print("extract done", flush=True)


if __name__ == "__main__":
    main()
