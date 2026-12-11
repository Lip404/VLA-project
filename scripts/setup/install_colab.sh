#!/usr/bin/env bash
# install_colab.sh — rebuild the GR00T / RoboCasa environment on a Colab runtime.
#
# Unverified on Colab as of 2026-12-03 (see docs/environment_reproduction.md).
# Every stage is skippable so a failed run does not force a full restart:
#   SKIP_APT=1 SKIP_CONDA=1 SKIP_TORCH=1 SKIP_SIM=1 SKIP_GR00T=1 SKIP_CHECK=1
#
# Usage:
#   bash scripts/setup/install_colab.sh
#
# Assumes the GR00T and robocasa sources are already unpacked under $WORK
# (see docs/environment_reproduction.md section 2), because both are pinned
# trees, not upstream clones.

set -uo pipefail

WORK="${WORK:-/content}"
PROJECT_ROOT="${PROJECT_ROOT:-$WORK/VLA-project}"
CONDA_DIR="$WORK/miniconda3"
ENV_PATH="${ENV_PATH:-$WORK/robocasa-env}"
PATCH_DIR="$PROJECT_ROOT/scripts/setup/patches"

GR00T_SRC="${GR00T_SRC:-$WORK/gr00t_stack/gr00t_robocasa}"
ROBOCASA_SRC="${ROBOCASA_SRC:-$WORK/gr00t_stack/robocasa}"

PY310="3.10"

log()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

# ------------------------------------------------- pack / restore modes
# /content is wiped when a Colab runtime disconnects, so a built env only
# survives if it is parked on Drive. Both directions assume the *same* path
# ($ENV_PATH), because a conda prefix env hardcodes its own location; unpacking
# to a different directory means every script under bin/ points at nothing.
DRIVE="${DRIVE:-$WORK/drive/MyDrive}"
ASSETS="${ASSETS:-$DRIVE/VLA-assets}"
ENV_TARBALL="$ASSETS/robocasa-env.tar.gz"

case "${1:-}" in
  --pack)
    log "pack $ENV_PATH -> $ENV_TARBALL"
    [ -x "$ENV_PATH/bin/python" ] || die "no env at $ENV_PATH to pack"
    mkdir -p "$ASSETS"
    tar -czf "$ENV_TARBALL" -C "$(dirname "$ENV_PATH")" "$(basename "$ENV_PATH")"
    ls -lh "$ENV_TARBALL"
    echo "restore later with: bash $0 --restore"
    exit 0
    ;;
  --restore)
    log "restore $ENV_TARBALL -> $ENV_PATH"
    [ -f "$ENV_TARBALL" ] || die "not found: $ENV_TARBALL — mount Drive first"
    mkdir -p "$(dirname "$ENV_PATH")"
    tar -xzf "$ENV_TARBALL" -C "$(dirname "$ENV_PATH")"
    "$ENV_PATH/bin/python" -V || die "restored env does not run — path mismatch?"
    echo "restored; now run the install script with SKIP_CONDA=1 SKIP_TORCH=1 SKIP_SIM=1 SKIP_GR00T=1"
    exit 0
    ;;
esac

# ---------------------------------------------------------------- 1. apt
if [ "${SKIP_APT:-0}" != "1" ]; then
  log "apt packages"
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \
    libgl1 libegl1 libgles2 libglu1-mesa libsm6 libxext6 \
    ffmpeg build-essential cmake xvfb >/dev/null
  echo "installed: libgl1 libegl1 libgles2 libglu1-mesa libsm6 libxext6 ffmpeg build-essential cmake xvfb"
else
  log "apt: skipped"
fi

# -------------------------------------------------------------- 2. conda
# Prefix env on purpose: `conda create -p` works whether conda comes from
# miniconda, a system install, or the one Colab ships, and it survives a
# base-env change. Colab's own conda is preferred when present — installing a
# second miniconda into /content just wastes a download every session.

find_conda() {
  local p
  for p in "$CONDA_DIR/bin/conda" /usr/local/bin/conda /opt/conda/bin/conda \
           "$(command -v conda 2>/dev/null || true)"; do
    [ -n "$p" ] && [ -x "$p" ] && { printf '%s' "$p"; return 0; }
  done
  return 1
}

if [ "${SKIP_CONDA:-0}" != "1" ]; then
  log "conda env (python $PY310, deliberately not Colab's python)"
  if CONDA_BIN="$(find_conda)"; then
    echo "using conda at $CONDA_BIN"
  else
    echo "no conda on this image, installing miniconda into $CONDA_DIR"
    curl -sL -o /tmp/miniconda.sh \
      https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
    CONDA_BIN="$CONDA_DIR/bin/conda"
  fi
  CONDA_BASE="$("$CONDA_BIN" info --base)"
  # shellcheck disable=SC1091
  source "$CONDA_BASE/etc/profile.d/conda.sh"

  if [ ! -x "$ENV_PATH/bin/python" ]; then
    conda create -y -q -p "$ENV_PATH" "python=$PY310"
  else
    echo "reusing the env already at $ENV_PATH"
  fi
  conda activate "$ENV_PATH"
  python -V
  case "$(python -V 2>&1)" in
    *"3.10."*) : ;;
    *) die "expected python 3.10.x, got $(python -V 2>&1) — stop here, do not continue" ;;
  esac
else
  log "conda: skipped"
  if CONDA_BASE="$("$(find_conda)" info --base)"; then
    # shellcheck disable=SC1091
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "$ENV_PATH" || warn "could not activate $ENV_PATH"
  else
    warn "no conda found; assuming you already activated an env"
  fi
fi

PIP="python -m pip"
$PIP install -q --upgrade pip wheel setuptools

# --------------------------------------------------------------- 3. torch
if [ "${SKIP_TORCH:-0}" != "1" ]; then
  log "torch 2.7.1 + cu126"
  $PIP install -q torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu126
  python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
assert torch.cuda.is_available(), "GPU not visible from torch — check the runtime type"
PY
else
  log "torch: skipped"
fi

# ------------------------------------------------- robosuite / robocasa
if [ "${SKIP_SIM:-0}" != "1" ]; then
  log "robosuite 1.5.2 + master overlay (20 files)"
  $PIP install -q robosuite==1.5.2 --no-deps
  SITE=$(python -c 'import robosuite,os;print(os.path.dirname(os.path.dirname(robosuite.__file__)))')
  tar -xzf "$PATCH_DIR/robosuite-1.5.2-master-overlay.tar.gz" -C "$SITE"
  N=$(grep -c load_model_on_init "$SITE/robosuite/environments/manipulation/manipulation_env.py" || true)
  echo "load_model_on_init occurrences: $N (expect 3; 0 means the overlay missed)"
  [ "$N" = "3" ] || warn "overlay looks wrong — robocasa will probably reject the env"

  log "robocasa 1.0.1 (editable, pinned tree)"
  [ -d "$ROBOCASA_SRC" ] || die "robocasa source not found at $ROBOCASA_SRC — unpack gr00t_stack.tar.gz first"
  $PIP install -q -e "$ROBOCASA_SRC" --no-deps
  # robocasa source fixes taken from upstream after the pinned tree was packed.
  # Same idempotent idiom as the gr00t patches: apply, or report already applied.
  for p in "$PATCH_DIR"/robocasa-fixes/*.patch; do
    [ -f "$p" ] || continue
    name=$(basename "$p")
    if patch -p1 -d "$ROBOCASA_SRC" --dry-run -s < "$p" >/dev/null 2>&1; then
      patch -p1 -d "$ROBOCASA_SRC" -s < "$p"
      echo "applied  $name"
    elif patch -p1 -d "$ROBOCASA_SRC" --dry-run -R -s < "$p" >/dev/null 2>&1; then
      echo "already  $name"
    else
      echo "[fail] cannot apply $name — the robocasa tree differs from the expected one"
    fi
  done
  # Deliberately not `pip install -r requirements.txt`: that file is just
  # `-e .`, which re-resolves setup.py's install_requires and would silently
  # downgrade tianshou to 0.4.10 and repin gymnasium. The source machine ran
  # tianshou 0.5.1, so the runtime libs stay in the pinned list further down.
  $PIP install -q pygame Pillow opencv-python pyyaml pynput tqdm termcolor \
    imageio h5py lxml hidapi "scipy==1.15.3" "numba==0.61.2" || warn "some robocasa runtime libs failed; check the pinned list"
else
  log "sim: skipped"
fi

# ---------------------------------------------------------------- gr00t
if [ "${SKIP_GR00T:-0}" != "1" ]; then
  log "gr00t 1.1.0 (editable) + three SDPA patches"
  [ -d "$GR00T_SRC" ] || die "gr00t source not found at $GR00T_SRC — unpack gr00t_stack.tar.gz first"
  $PIP install -q -e "$GR00T_SRC" --no-deps

  for p in "$PATCH_DIR"/000*.patch; do
    [ -f "$p" ] || continue
    if patch -p1 -d "$GR00T_SRC" --dry-run -s < "$p" >/dev/null 2>&1; then
      patch -p1 -d "$GR00T_SRC" -s < "$p"
      echo "applied $(basename "$p")"
    elif patch -p1 -d "$GR00T_SRC" --dry-run -R -s < "$p" >/dev/null 2>&1; then
      echo "already applied $(basename "$p")"
    else
      warn "cannot apply $(basename "$p") — the source tree differs from the one patched on the A100"
    fi
  done

  # trust_remote_code caches a copy of the model code; the patches are useless
  # until it is cleared (gr00t_setup_notes pitfall 14)
  rm -rf "$HOME/.cache/huggingface/modules/transformers_modules/eagle2_hg_model"
  echo "cleared transformers_modules cache"
else
  log "gr00t: skipped"
fi

# --------------------------------------------------------- pinned deps
log "pinned dependencies"
$PIP install -q \
  "transformers==4.51.3" "peft==0.17.0" "numpy==2.2.5" "mujoco==3.3.1" \
  "gymnasium==1.0.0" "protobuf==3.20.3" "tianshou==0.5.1" "av==12.3.0" \
  "huggingface_hub==0.36.2" "diffusers==0.30.2" "accelerate==1.15.0" \
  "timm==1.0.14" "einops==0.8.1" "safetensors==0.8.0" \
  "datasets==3.6.0" "lerobot==0.3.3"

# --------------------------------------------------------- final check
if [ "${SKIP_CHECK:-0}" != "1" ]; then
  log "version check"
  python - <<'PY'
import importlib
want = {
    "torch": "2.7.1", "transformers": "4.51.3", "peft": "0.17.0",
    "numpy": "2.2.5", "mujoco": "3.3.1", "gymnasium": "1.0.0",
    "robosuite": "1.5.2", "robocasa": "1.0.1",
}
bad = []
for mod, expect in want.items():
    try:
        m = importlib.import_module(mod)
        got = getattr(m, "__version__", "?")
        flag = "" if str(got).startswith(expect) else f"  <-- expected {expect}"
        print(f"  {mod:14s} {got}{flag}")
        if flag:
            bad.append(mod)
    except Exception as e:
        print(f"  {mod:14s} IMPORT FAILED: {e}")
        bad.append(mod)
if bad:
    print("\nmismatched:", ", ".join(bad))
else:
    print("\nall pinned versions match the source machine")
PY
fi

cat <<'NEXT'

Environment stage done. Nothing else to run by hand:

  bash scripts/setup/restore_colab.sh

That script is idempotent. It sees this env already built and the source trees
already unpacked, so it skips straight to fetching the 3D assets, both
checkpoints and the System-2 LoRA, then runs the render smoke test.

Then the regression probe (docs/environment_reproduction.md §8):

  python scripts/sim/probe_atomic_task.py --env robocasa/OpenCabinet --seeds 0,1,2
  # expect 2/3 against the old box
NEXT