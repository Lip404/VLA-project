#!/usr/bin/env bash
# restore_colab.sh — rebuild the working state on a fresh Colab runtime.
#
# Run this after mounting Drive. Nothing is compiled and nothing is resolved:
# the env comes down as a tarball, the source trees come down as a tarball,
# and the repo comes from GitHub. That is why this takes minutes instead of
# the hour a cold install needs.
#
#   from google.colab import drive; drive.mount('/content/drive')
#   !bash /content/VLA-project/scripts/setup/restore_colab.sh
#
# Idempotent: anything already unpacked is left alone.

set -uo pipefail

WORK="${WORK:-/content}"
ASSETS="${ASSETS:-$WORK/drive/MyDrive/VLA-assets}"
ENV_PATH="${ENV_PATH:-$WORK/robocasa-env}"
PROJECT_ROOT="${PROJECT_ROOT:-$WORK/VLA-project}"
BRANCH="${BRANCH:-feat-sim-system1-integration}"
REPO="${REPO:-https://github.com/Lip404/VLA-project.git}"

log() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\033[31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

[ -d "$WORK/drive/MyDrive" ] || \
  die "Drive is not mounted. Run drive.mount('/content/drive') first."

log "1/4 system libraries"
# These cannot live inside the conda tarball: libGL and libEGL are loaded by
# MuJoCo at runtime from the system paths, not from site-packages.
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  libgl1 libegl1 libgles2 libglu1-mesa libsm6 libxext6 libosmesa6 ffmpeg \
  >/dev/null 2>&1
echo "ok"

log "2/4 conda env from Drive"
if [ -x "$ENV_PATH/bin/python" ]; then
  echo "already at $ENV_PATH, skipping unpack"
else
  [ -f "$ASSETS/robocasa-env.tar.gz" ] || die "missing $ASSETS/robocasa-env.tar.gz"
  # Must unpack to exactly $ENV_PATH: a conda prefix env hardcodes its own
  # location in every script under bin/, so a different path yields a dead env.
  tar -xzf "$ASSETS/robocasa-env.tar.gz" -C "$WORK"
fi
"$ENV_PATH/bin/python" -V || die "restored python does not run — wrong unpack path?"

log "3/4 source trees"
if [ -d "$WORK/gr00t_stack/gr00t_robocasa" ] && [ -d "$WORK/gr00t_stack/robocasa" ]; then
  echo "already present, skipping unpack"
else
  mkdir -p "$WORK/gr00t_stack"
  tar -xzf "$ASSETS/gr00t_stack.tar.gz" -C "$WORK/gr00t_stack"
fi
ls "$WORK/gr00t_stack"
# These two trees are referenced by the editable installs baked into the env
# tarball. Their paths are as fixed as the env's own.

log "4/4 repo"
if [ -d "$PROJECT_ROOT/.git" ]; then
  git -C "$PROJECT_ROOT" fetch -q origin "$BRANCH"
  git -C "$PROJECT_ROOT" checkout -q "$BRANCH"
  git -C "$PROJECT_ROOT" pull -q --ff-only
else
  git clone -q -b "$BRANCH" "$REPO" "$PROJECT_ROOT"
fi
git -C "$PROJECT_ROOT" rev-parse --short HEAD

cat <<EOF

restored. call the interpreter by absolute path, no conda activate needed:

  $ENV_PATH/bin/python

smoke test:

  export MUJOCO_GL=egl
  $ENV_PATH/bin/python $PROJECT_ROOT/scripts/debug/check_render.py

checkpoints are not in this restore (too large for Drive). fetch them per
session and point SYMLINK or the eval script at them before running inference.
EOF