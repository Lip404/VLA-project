"""Render sanity check: save the three camera views as PNG and print their mean pixel value.

A mean pixel value in the tens-to-~150 range means the scene renders correctly;
a value near zero means a black frame.

Usage (from the project root):

    export MUJOCO_GL=egl
    python scripts/sim/check_render.py --output-dir outputs/render_check
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio

CAMERA_KEYS = [
    "robot0_agentview_left_image",
    "robot0_agentview_right_image",
    "robot0_eye_in_hand_image",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--env-name", default="PickPlaceCounterToCabinet")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--size", type=int, default=256,
                        help="camera width and height; the 128 default is too coarse for a VLM")
    parser.add_argument("--output-dir", default=".", help="where the PNGs are written")
    args = parser.parse_args()

    import robocasa  # noqa: F401
    from robocasa.utils.env_utils import create_env

    env = create_env(
        env_name=args.env_name,
        robots=["PandaOmron"],
        seed=args.seed,
        camera_widths=args.size,
        camera_heights=args.size,
    )
    obs = env.reset()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # MuJoCo renders images vertically flipped; reverse rows before saving
    for key in CAMERA_KEYS:
        img = obs[key][::-1]
        imageio.imwrite(out_dir / f"{key}.png", img)
        print(key, img.shape, "mean pixel:", img.mean())


if __name__ == "__main__":
    main()
