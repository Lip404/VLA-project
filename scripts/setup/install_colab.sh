#!/usr/bin/env bash
# install_colab.sh — rebuild the GR00T / RoboCasa environment on a Colab runtime.
#
# Unverified on Colab as of 2026-12-03 (see docs/ENVIRONMENT_REPRODUCTION.md).
# Every stage is skippable so a failed run does not force a full restart:
#   SKIP_APT=1 SKIP_CONDA=1 SKIP_TORCH=1 SKIP_SIM=1 SKIP_GR00T=1 SKIP_CHECK=1
#
# Usage:
#   bash scripts/setup/install_colab.sh
#
# Assumes the GR00T and robocasa sources are already unpacked under $WORK
# (see docs/ENVIRONMENT_REPRODUCTION.md section 2), because both are pinned
# trees, not upstream clones.

set -uo pipefail

WORK="${WORK:-/content}"
PROJECT_ROOT="${PROJECT_ROOT:-$WORK/VLA-project}"
CONDA_DIR="$WORK/miniconda3"
ENV_NAME="robocasa"
PATCH_DIR="$PROJECT_ROOT/scripts/setup/patches"

GR00T_SRC="${GR00T_SRC:-$WORK/gr00t_stack/gr00t_robocasa}"
ROBOCASA_SRC="${ROBOCASA_SRC:-$WORK/gr00t_stack/robocasa}"

PY310="3.10"

log()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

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
if [ "${SKIP_CONDA:-0}" != "1" ]; then
  log "conda env (python $PY310, deliberately not Colab's python)"
  if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    curl -sL -o /tmp/miniconda.sh \
      https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
    bash /tmp/miniconda.sh -b -p "$CONDA_DIR"
  fi
  # shellcheck disable=SC1091
  source "$CONDA_DIR/etc/profile.d/conda.sh"
  if ! conda env list | grep -q "^$ENV_NAME "; then
    conda create -y -q -n "$ENV_NAME" "python=$PY310"
  fi
  conda activate "$ENV_NAME"
  python -V
  case "$(python -V 2>&1)" in
    *"3.10."*) : ;;
    *) die "expected python 3.10.x, got $(python -V 2>&1) — stop here, do not continue" ;;
  esac
else
  log "conda: skipped"
  # shellcheck disable=SC1091
  [ -f "$CONDA_DIR/etc/profile.d/conda.sh" ] && source "$CONDA_DIR/etc/profile.d/conda.sh"
  conda activate "$ENV_NAME" 2>/dev/null || warn "could not activate $ENV_NAME"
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
  echo "load_model_on_init occurrences: $N (expect 4)"
  [ "$N" = "4" ] || warn "overlay looks wrong — robocasa will probably reject the env"

  log "robocasa 1.0.1 (editable, pinned tree)"
  [ -d "$ROBOCASA_SRC" ] || die "robocasa source not found at $ROBOCASA_SRC — unpack gr00t_stack.tar.gz first"
  $PIP install -q -e "$ROBOCASA_SRC" --no-deps
  $PIP install -q -r "$ROBOCASA_SRC/requirements.txt" || warn "robocasa requirements partially failed; re-check the pins below"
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
  # until it is cleared (GR00T_SETUP_NOTES pitfall 14)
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

Environment stage done. Next, in order (docs/ENVIRONMENT_REPRODUCTION.md §8):

  1. export MUJOCO_GL=egl          # or xvfb-run + MUJOCO_GL=glx if EGL fails
  2. python scripts/debug/check_render.py
  3. python scripts/sim/sim_atomic_probe.py --env robocasa/OpenCabinet --seeds 0,1,2
     expect 2/3 — this is the regression test against the old box
  4. download the checkpoint and assets (§7) before running anything heavier
NEXT