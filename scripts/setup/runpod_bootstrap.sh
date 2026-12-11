#!/usr/bin/env bash
# runpod_bootstrap.sh — bring a Runpod pod to the same state restore_colab.sh
# gives a Colab runtime, with everything kept on the network volume.
#
# The packed conda env hardcodes its prefix /content/robocasa-env, so the env
# cannot simply live elsewhere. This script makes /content a symlink to the
# network volume (/workspace), lays the three Drive files out where
# restore_colab.sh expects a mounted Drive, and then runs restore_colab.sh
# unchanged. Run it after every pod start: the symlink and the apt libraries
# live on the container disk and are gone after a restart; everything else is
# on the volume and is skipped when already present.
#
# First start (three Drive files shared as "anyone with the link"):
#
#   git clone -q https://github.com/Lip404/VLA-project.git /workspace/VLA-project
#   bash /workspace/VLA-project/scripts/setup/runpod_bootstrap.sh \
#       --env-url   'https://drive.google.com/file/d/<id>/view' \
#       --stack-url 'https://drive.google.com/file/d/<id>/view' \
#       --lora-url  'https://drive.google.com/file/d/<id>/view'
#
# Every later start:
#
#   bash /workspace/VLA-project/scripts/setup/runpod_bootstrap.sh
#
# Options: --keep-tarball keeps the 3.7 GB env tarball after unpacking (it is
# deleted by default to save volume space; the Drive copy remains).

set -uo pipefail

VOL="${VOL:-/workspace}"
WORK=/content
ENV_URL="" STACK_URL="" LORA_URL="" KEEP_TARBALL=0

log()  { printf '\n\033[1m== %s\033[0m\n' "$*"; }
warn() { printf '\033[33m[warn]\033[0m %s\n' "$*"; }
die()  { printf '\033[31m[fail]\033[0m %s\n' "$*" >&2; exit 1; }

while [ $# -gt 0 ]; do
  case "$1" in
    --env-url)      ENV_URL="$2"; shift 2 ;;
    --stack-url)    STACK_URL="$2"; shift 2 ;;
    --lora-url)     LORA_URL="$2"; shift 2 ;;
    --keep-tarball) KEEP_TARBALL=1; shift ;;
    -h|--help)      sed -n '2,26p' "$0"; exit 0 ;;
    *)              die "unknown option $1 (see --help)" ;;
  esac
done

[ "$(id -u)" = 0 ] || die "run as root (the default user on a Runpod pod)"
[ -d "$VOL" ] || die "$VOL does not exist: attach the network volume to this pod"
mountpoint -q "$VOL" || warn "$VOL is not a separate mount: data may not survive the pod"

log "1/5 /content -> $VOL"
if [ -L "$WORK" ]; then
  [ "$(readlink -f "$WORK")" = "$(readlink -f "$VOL")" ] || die "$WORK points elsewhere: $(readlink "$WORK")"
  echo "already linked"
elif [ -e "$WORK" ]; then
  die "$WORK exists and is not a symlink; move it away first"
else
  ln -s "$VOL" "$WORK" && echo "linked"
fi

log "2/5 Drive layout on the volume"
ASSETS="$WORK/drive/MyDrive/VLA-assets"
mkdir -p "$ASSETS"
echo "$ASSETS"

need_env=1;   [ -x "$WORK/robocasa-env/bin/python" ] && need_env=0
need_stack=1; [ -d "$WORK/gr00t_stack/robocasa" ] && [ -d "$WORK/gr00t_stack/gr00t_robocasa" ] && need_stack=0
need_lora=1;  [ -f "$WORK/weights/system2_subtask_lora/adapter_model.safetensors" ] && need_lora=0

drive_id() {  # share link, uc?id= link or bare id -> file id
  local u="$1" id
  id=$(printf '%s' "$u" | sed -n 's#.*/d/\([A-Za-z0-9_-]\{10,\}\).*#\1#p')
  [ -n "$id" ] || id=$(printf '%s' "$u" | sed -n 's#.*[?&]id=\([A-Za-z0-9_-]\{10,\}\).*#\1#p')
  [ -n "$id" ] || id=$(printf '%s' "$u" | grep -E '^[A-Za-z0-9_-]{10,}$')
  printf '%s' "$id"
}

fetch() {  # fetch <url> <file name> <minimum bytes>
  local url="$1" dest="$ASSETS/$2" min="$3"
  if [ -f "$dest" ] && [ "$(stat -c %s "$dest")" -ge "$min" ]; then
    echo "[drive] $2 already here"; return 0
  fi
  [ -n "$url" ] || die "$2 is needed: pass its Drive share link (--env-url / --stack-url / --lora-url)"
  python3 -m pip install -q gdown >/dev/null 2>&1 || die "pip install gdown failed"
  # Pass gdown a plain uc?id= URL: every gdown version accepts it, while the
  # --fuzzy flag for share links was removed in newer releases.
  local id
  id=$(drive_id "$url")
  [ -n "$id" ] || die "cannot find a Drive file id in: $url"
  echo "[drive] downloading $2 (id $id)"
  python3 -m gdown -q "https://drive.google.com/uc?id=$id" -O "$dest" \
    || die "download of $2 failed; is the file shared as 'anyone with the link'?"
  [ "$(stat -c %s "$dest")" -ge "$min" ] || die "$2 is smaller than expected; Drive may have returned an error page"
}

log "3/5 Drive files"
[ $need_env = 1 ]   && fetch "$ENV_URL"   robocasa-env.tar.gz           3000000000
[ $need_stack = 1 ] && fetch "$STACK_URL" gr00t_stack.tar.gz            50000000
[ $need_lora = 1 ]  && fetch "$LORA_URL"  system2_subtask_lora.tar.gz   20000000
echo "env needed: $need_env, sources needed: $need_stack, lora needed: $need_lora"

log "4/5 checks"
avail_gb=$(df -BG --output=avail "$VOL" | tail -1 | tr -dc 0-9)
echo "free on $VOL: ${avail_gb} GB"
if [ ! -d "$WORK/gr00t_stack/robocasa/robocasa/models/assets/objects" ] && [ "${avail_gb:-0}" -lt 45 ]; then
  warn "first restore needs about 45 GB free (assets 23, env 8, checkpoints 11); resize the volume"
fi
tmp_gb=$(df -BG --output=avail /tmp | tail -1 | tr -dc 0-9)
[ "${tmp_gb:-0}" -ge 10 ] || warn "/tmp has ${tmp_gb} GB; the GR00T download stages ~7 GB there. Use a container disk >= 20 GB"
if ! ldconfig -p 2>/dev/null | grep -q libEGL_nvidia; then
  warn "libEGL_nvidia is not visible: MUJOCO_GL=egl rendering will probably fail."
  warn "Recreate the pod with env var NVIDIA_DRIVER_CAPABILITIES=all, or fall back to MUJOCO_GL=osmesa (slow)."
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || warn "nvidia-smi not available"

log "5/5 restore_colab.sh"
# Runpod's PyTorch templates export HF_HUB_ENABLE_HF_TRANSFER=1, but the packed
# env has no hf_transfer package, so every huggingface_hub download raises a
# ValueError. Plain downloads are fast enough here.
export HF_HUB_ENABLE_HF_TRANSFER=0
[ -d "$WORK/VLA-project/.git" ] || git clone -q https://github.com/Lip404/VLA-project.git "$WORK/VLA-project" \
  || die "cannot clone the repository"
WORK="$WORK" bash "$WORK/VLA-project/scripts/setup/restore_colab.sh" || die "restore_colab.sh failed (see above)"

if [ $KEEP_TARBALL = 0 ] && [ -f "$ASSETS/robocasa-env.tar.gz" ] && [ -x "$WORK/robocasa-env/bin/python" ]; then
  rm -f "$ASSETS/robocasa-env.tar.gz" && echo "removed the env tarball (the Drive copy remains)"
fi
df -h "$VOL" | tail -1
cat <<MSG

pod ready. Run experiments with results on the volume, e.g.

  export MUJOCO_GL=egl
  cd /content/VLA-project
  /content/robocasa-env/bin/python -u scripts/eval/run_eval_grid.py \\
      --config configs/experiments/p0_baseline.json --out-root /workspace/outputs/grids

Long runs survive a closed browser; start them with nohup and follow the log.
MSG
