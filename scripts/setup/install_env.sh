#!/usr/bin/env bash
# Build the RoboCasa + GR00T N1.5 environment on a fresh rented GPU box.
#
# Tested on matpool Ubuntu 20.04, Python 3.10, RTX 4090 and A100-PCIE-40GB.
#
# Usage:
#   bash install_env.sh 2>&1 | tee /root/install_env.log
#
# Read the log afterwards: this script uses `set -x` but not `set -e`, so a
# "finished" log can still hide a failed step (notably the pip batch).
#
# After the script, run the smoke checks printed at the end, then see
# docs/GR00T_SETUP_NOTES.md for evaluation.

set -x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --------------------------------------------------------------------- system libs
# The nvidia-cuda apt source in this image is usually out of sync with the
# mirror; its failure is harmless because torch comes from pip.
apt-get update || true
apt-get install -y libosmesa6-dev libglew-dev libgl1-mesa-glx libglu1-mesa xvfb || true

# --------------------------------------------------------------------- pip index
# The tuna mirror returns "from versions: none" for several pinned packages and
# for build-isolation setuptools. Move the stale configs away, use official PyPI.
mkdir -p /root/pip_conf_backup
mv /root/.pip/pip.conf /root/pip_conf_backup/pip.conf.rootpip 2>/dev/null || true
mv /root/.config/pip/pip.conf /root/pip_conf_backup/pip.conf.configpip 2>/dev/null || true
pip config set global.index-url https://pypi.org/simple/

pip install "PyOpenGL==3.1.6"
pip install torch==2.7.1

# --------------------------------------------------------------------- sources
# robosuite from source: PyPI stops at 1.5.2, which lacks the
# `load_model_on_init` kwarg that current robocasa passes in.
cd /root
[ -d robosuite ] || for i in 1 2 3; do git clone https://github.com/ARISE-Initiative/robosuite.git && break; sleep 5; done
cd /root/robosuite && pip install -e . --config-settings editable_mode=compat

cd /root
[ -d robocasa ] || git clone https://github.com/robocasa/robocasa.git
cd /root/robocasa && pip install -e . --config-settings editable_mode=compat

# GR00T N1.5 needs this fork: the upstream NVIDIA/Isaac-GR00T repo is the
# N1.6/N1.7 generation and cannot load this checkpoint.
cd /root
[ -d gr00t_robocasa ] || git clone https://github.com/robocasa-benchmark/Isaac-GR00T.git gr00t_robocasa
cd /root/gr00t_robocasa && pip install -e . --no-deps

# --------------------------------------------------------------------- pinned batch
# Installed after the editable installs, because robocasa's loose requirements
# otherwise downgrade gymnasium, protobuf, tianshou and av below what gr00t needs.
pip install albumentations==1.4.18 "av==12.3.0" blessings==1.7 dm_tree==0.1.8 einops==0.8.1 \
    gymnasium==1.0.0 h5py "hydra-core==1.3.2" "imageio==2.34.2" kornia==0.7.4 "matplotlib==3.10.0" \
    numpydantic==1.6.7 omegaconf==2.3.0 "opencv_python_headless==4.11.0.86" "pandas==2.2.3" \
    "pydantic==2.10.6" PyYAML==6.0.2 "Requests==2.32.3" tianshou==0.5.1 "timm==1.0.14" \
    "tqdm==4.67.1" "transformers==4.51.3" "typing_extensions==4.12.2" pyarrow wandb \
    "fastparquet==2024.11.0" accelerate "protobuf==3.20.3" "onnx==1.15.0" tyro pytest "peft==0.17.0" zmq

# diffusers 0.30.x still calls huggingface_hub.resolve_revision(), removed in hub 1.x.
pip install "huggingface_hub<1.0" "diffusers==0.30.2"

# A half-installed flash_attn breaks `import transformers` globally, not just the model.
pip uninstall -y flash_attn || true

# --------------------------------------------------------------------- SDPA patch
python "$SCRIPT_DIR/patch_eagle25_sdpa.py"
rm -rf /root/.cache/huggingface/modules/transformers_modules

# --------------------------------------------------------------------- assets and weights
python "$SCRIPT_DIR/download_hf_data.py"
python "$SCRIPT_DIR/extract_assets.py"
python "$SCRIPT_DIR/arrange_assets.py"

# --------------------------------------------------------------------- verify
cat <<'TIP'

Verify manually:

  export MUJOCO_GL=glx
  xvfb-run -a -s "-screen 0 1280x1024x24" python - <<'PY'
  from robocasa.utils.env_utils import create_env
  env = create_env(env_name="PickPlaceCounterToCabinet", robots=["PandaOmron"],
                   seed=0, camera_widths=256, camera_heights=256)
  print("obs keys:", len(env.reset()))
  env.close()
  PY
  # expected: obs keys: 32

  cd /root/gr00t_robocasa && python - <<'PY'
  from gr00t.experiment.data_config import DATA_CONFIG_MAP
  from gr00t.model.policy import Gr00tPolicy
  dc = DATA_CONFIG_MAP["panda_omron"]
  Gr00tPolicy(model_path="/root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000",
              modality_config=dc.modality_config(), modality_transform=dc.transform(),
              embodiment_tag="new_embodiment", denoising_steps=4)
  print("policy loaded")
  PY

  # then one real episode: docs/GR00T_SETUP_NOTES.md, section 8.
  # Reference: success rate 0.80 (4/5) on PickPlaceCounterToCabinet with
  # atomic_seen/checkpoint-60000; failures on single episodes are normal.

TIP
