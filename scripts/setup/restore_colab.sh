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
BRANCH="${BRANCH:-main}"
REPO="${REPO:-https://github.com/Lip404/VLA-project.git}"

log() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
die() { printf '\033[31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

[ -d "$WORK/drive/MyDrive" ] || \
  die "Drive is not mounted. Run drive.mount('/content/drive') first."

log "1/8 system libraries"
# These cannot live inside the conda tarball: libGL and libEGL are loaded by
# MuJoCo at runtime from the system paths, not from site-packages.
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
  libgl1 libegl1 libgles2 libglu1-mesa libsm6 libxext6 libosmesa6 ffmpeg \
  >/dev/null 2>&1
echo "ok"

log "2/8 conda env from Drive"
if [ -x "$ENV_PATH/bin/python" ]; then
  echo "already at $ENV_PATH, skipping unpack"
else
  [ -f "$ASSETS/robocasa-env.tar.gz" ] || die "missing $ASSETS/robocasa-env.tar.gz"
  # Must unpack to exactly $ENV_PATH: a conda prefix env hardcodes its own
  # location in every script under bin/, so a different path yields a dead env.
  tar --no-same-owner -xzf "$ASSETS/robocasa-env.tar.gz" -C "$WORK"
fi
"$ENV_PATH/bin/python" -V || die "restored python does not run — wrong unpack path?"

log "3/8 source trees"
if [ -d "$WORK/gr00t_stack/gr00t_robocasa" ] && [ -d "$WORK/gr00t_stack/robocasa" ]; then
  echo "already present, skipping unpack"
else
  mkdir -p "$WORK/gr00t_stack"
  tar --no-same-owner -xzf "$ASSETS/gr00t_stack.tar.gz" -C "$WORK/gr00t_stack"
fi
ls "$WORK/gr00t_stack"
# These two trees are referenced by the editable installs baked into the env
# tarball. Their paths are as fixed as the env's own.

log "4/8 big files (3D assets + both checkpoints, in parallel)"
# Everything below is public and re-downloadable, so none of it lives on Drive.
# They are fetched concurrently because each is network-bound: run in sequence
# this step costs about 12 minutes, run together about 6.
ASSETS_DIR="$WORK/gr00t_stack/robocasa/robocasa/models/assets"
CKPT_DIR="${CKPT_DIR:-$WORK/weights}"
mkdir -p "$CKPT_DIR"

PY="$ENV_PATH/bin/python"

fetch_assets() {
  # The source tarball carries code only: robocasa ships its meshes, textures
  # and object models as a separate ~11 GB Box download. Without this the env
  # builds fine and then dies at reset() with FileNotFoundError on some
  # .../cabinet_panels/*/model.xml.
  #
  # The guard has to name a file that only the big download provides. It used to
  # test "assets/fixtures exists and is non-empty", which the source tree itself
  # satisfies: it ships a 3.5 MB stub of that directory, so the check passed and
  # the download was skipped, and the render died exactly as if nothing had been
  # fetched. CabinetDoorPanel003 is one of the meshes carried only by the zip.
  local marker="$ASSETS_DIR/fixtures/cabinets/cabinet_panels/CabinetDoorPanel003/model.xml"
  if [ -f "$marker" ]; then
    echo "[assets] already present"; return 0
  fi
  echo "[assets] downloading ~11 GB"
  echo y | "$PY" -m robocasa.scripts.download_kitchen_assets --type all
}

fetch_gr00t() {
  local target="$CKPT_DIR/gr00t_n15_atomic"
  if [ -f "$target/config.json" ]; then echo "[gr00t] already present"; return 0; fi
  echo "[gr00t] downloading ~7.6 GB"
  "$PY" - "$CKPT_DIR" <<'PY'
import sys, os, shutil
from huggingface_hub import snapshot_download
dst = os.path.join(sys.argv[1], "gr00t_n15_atomic")
staging = "/tmp/_hf_gr00t"
p = snapshot_download(
    "robocasa/robocasa365_checkpoints",
    local_dir=staging,
    allow_patterns=["gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000/*"],
    ignore_patterns=["*optimizer.pt"],
)
# the repo nests the checkpoint five levels deep; flatten it so the path
# matches the source machine: weights/gr00t_n15_atomic/config.json
src = os.path.join(p, "gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000")
shutil.rmtree(dst, ignore_errors=True)
shutil.copytree(src, dst)
shutil.rmtree(staging, ignore_errors=True)
print("[gr00t] ->", dst)
PY
}

fetch_qwen() {
  local target="$CKPT_DIR/Qwen2-VL-2B-Instruct"
  if [ -f "$target/config.json" ]; then echo "[qwen] already present"; return 0; fi
  echo "[qwen] downloading ~7.2 GB"
  "$PY" - "$CKPT_DIR" <<'PY'
import sys, os
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2-VL-2B-Instruct",
                  local_dir=os.path.join(sys.argv[1], "Qwen2-VL-2B-Instruct"))
PY
}

fetch_assets & p1=$!
fetch_gr00t  & p2=$!
fetch_qwen    & p3=$!
rc=0
wait $p1 || rc=1
wait $p2 || rc=1
wait $p3 || rc=1
[ $rc -eq 0 ] || die "one or more big-file downloads failed, re-run to resume"
du -sh "$ASSETS_DIR" "$CKPT_DIR/gr00t_n15_atomic" "$CKPT_DIR/Qwen2-VL-2B-Instruct"

log "5/8 system2 LoRA"
# The only weight we cannot re-download: it is self-trained, 33 MB. It lives on
# Drive because it is too small to be worth a CDN hop and too precious to lose.
LORA_DIR="$CKPT_DIR/system2_subtask_lora"
if [ -f "$LORA_DIR/adapter_model.safetensors" ]; then
  echo "already present"
elif [ -f "$ASSETS/system2_subtask_lora.tar.gz" ]; then
  mkdir -p "$LORA_DIR"
  tar --no-same-owner -xzf "$ASSETS/system2_subtask_lora.tar.gz" -C "$LORA_DIR"
  echo "restored adapter: $(du -sh "$LORA_DIR" | cut -f1)"
else
  echo "[warn] $ASSETS/system2_subtask_lora.tar.gz not found."
  echo "       System-1 inference works without it; System-2 will not."
fi

log "6/8 repo"
if [ -d "$PROJECT_ROOT/.git" ]; then
  git -C "$PROJECT_ROOT" fetch -q origin "$BRANCH"
  git -C "$PROJECT_ROOT" checkout -q "$BRANCH"
  git -C "$PROJECT_ROOT" pull -q --ff-only
else
  git clone -q -b "$BRANCH" "$REPO" "$PROJECT_ROOT"
fi
git -C "$PROJECT_ROOT" rev-parse --short HEAD
# Make `import vla` work from any directory. --no-deps: the pinned stack in the
# restored env must not be touched. Non-fatal: scripts also run from the repo root.
"$PY" -m pip install -q -e "$PROJECT_ROOT" --no-deps \
  || echo "WARN: editable install failed; run scripts from $PROJECT_ROOT instead"

log "7/8 gr00t SDPA patches"
# The source tarball on Drive is the *unpatched* tree: no flash-attn lives in
# this image, so without these three patches the policy dies on import with
# ModuleNotFoundError while loading radio_model.py. install_colab.sh has always
# applied them; restore silently did not, which is why a restored session could
# render fine and still fail the moment it tried to load GR00T.
#
# Order matters: patch first, then clear the cache. transformers copies the
# .py files from DEFAULT_EAGLE_PATH into ~/.cache/huggingface/modules/
# transformers_modules/eagle2_hg_model at import time and reuses that copy
# forever, so a stale cache silently shadows a freshly patched tree.
GR00T_SRC="$WORK/gr00t_stack/gr00t_robocasa"
PATCH_DIR="$PROJECT_ROOT/scripts/setup/patches"
for p in "$PATCH_DIR"/000*.patch; do
  [ -f "$p" ] || continue
  name=$(basename "$p")
  if patch -p1 -d "$GR00T_SRC" --dry-run -s < "$p" >/dev/null 2>&1; then
    patch -p1 -d "$GR00T_SRC" -s < "$p"
    echo "applied  $name"
  elif patch -p1 -d "$GR00T_SRC" --dry-run -R -s < "$p" >/dev/null 2>&1; then
    echo "already  $name"
  else
    echo "[fail] cannot apply $name — the source tree differs from the patched one"
  fi
done
rm -rf "$HOME/.cache/huggingface/modules/transformers_modules/eagle2_hg_model"
echo "cleared transformers_modules cache"
grep -c "flash_attn_unpadded_qkvpacked_func = None" \
  "$GR00T_SRC/gr00t/model/backbone/eagle2_hg_model/radio_model.py" \
  | xargs -I{} echo "radio_model.py patch marker: {} (expect 1)"

# robocasa source fixes taken from upstream after the pinned tree was packed.
# Same idempotent idiom as the gr00t patches: apply, or report already applied.
for p in "$PATCH_DIR"/robocasa-fixes/*.patch; do
  [ -f "$p" ] || continue
  name=$(basename "$p")
  if patch -p1 -d "$WORK/gr00t_stack/robocasa" --dry-run -s < "$p" >/dev/null 2>&1; then
    patch -p1 -d "$WORK/gr00t_stack/robocasa" -s < "$p"
    echo "applied  $name"
  elif patch -p1 -d "$WORK/gr00t_stack/robocasa" --dry-run -R -s < "$p" >/dev/null 2>&1; then
    echo "already  $name"
  else
    echo "[fail] cannot apply $name — the robocasa tree differs from the expected one"
  fi
done

log "8/8 smoke test"
export MUJOCO_GL=egl
(cd "$PROJECT_ROOT" && PYTHONPATH="$PROJECT_ROOT" "$PY" scripts/sim/check_render.py --output-dir outputs/render_check) 2>&1 | tail -6

cat <<EOF

restored. call the interpreter by absolute path, no conda activate needed:

  $ENV_PATH/bin/python

weights now live at:

  $CKPT_DIR/gr00t_n15_atomic        (8 files, ~7.6 GB)   public, re-downloaded
  $CKPT_DIR/Qwen2-VL-2B-Instruct    (~7.2 GB)            public, re-downloaded
  $CKPT_DIR/system2_subtask_lora    (33 MB)              self-trained, from Drive

The two public ones are flat directories with config.json at the top — the same
layout the source machine used, so scripts can point straight at them.
EOF