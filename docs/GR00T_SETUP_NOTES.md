# GR00T N1.5 on a rented GPU box — build, restore and field notes

Single source of truth for getting RoboCasa + GR00T N1.5 (atomic-seen
`checkpoint-60000`) running on a matpool instance. Supersedes the earlier
rebuild checklist that used to live in `CARD_REBUILD_NOTES.md`.

## Status timeline

| date | machine | outcome |
| --- | --- | --- |
| 2026-11-25 | RTX 4090, region 2, 2.20 CNY/h | simulator runs, checkpoint loads, 1 episode 70.8 s (failure, expected) |
| 2026-11-27 | A100-PCIE-40GB, region 16 | full rebuild from scripts; `obs keys: 32`, `policy loaded`, 1 episode success |
| 2026-11-30 | A100, region 16 (`q38z37`) | 3 experiments; 5-episode baseline 0.80 (4/5); data backed up to `/mnt` |
| 2026-12-01 | A100, region 16 (`qj3z4r`) | restored from netdisk in ~50 min; smoke passes again |

The old note "A100 is 5x slower than the 4090 (348.6 s/episode)" was wrong.
348.6 s was a failed episode running the full 750-step budget. Successful
episodes take 2-2.5 min, failed ones 5-6 min, on both GPUs. The bottleneck is
CPU-side physics plus three 256x256 soft-rendered cameras, not the model:
`nvidia-smi` shows ~0 % utilisation and ~6.4 GB VRAM during an episode.

## 1. Build from scratch (~1 h)

```bash
apt-get update || true
apt-get install -y libosmesa6-dev libglew-dev libgl1-mesa-glx libglu1-mesa xvfb
pip config set global.index-url https://pypi.org/simple/
bash scripts/setup/install_env.sh
python scripts/setup/patch_eagle25_sdpa.py
python scripts/setup/download_hf_data.py       # HF mirror, IPv4 only
python scripts/setup/extract_assets.py       # no skip guards on purpose
python scripts/setup/arrange_assets.py
```

`install_env.sh` has `set -x` but no `set -e`, so a log that "finishes" may hide
failed steps. Read the log, do not trust the exit status.

## 2. Restore from the netdisk backup (~30 min, preferred)

The netdisk (`/mnt`, 55 GB after expansion) holds everything except the pip
install step:

```
/mnt/backup_20261130/
  assets/_downloads/          5 zips, 9.9 GB
  weights/gr00t_n15_atomic/   8 files, 7.1 GB
  venv_robocasa.tar.gz        3.5 GB (compressed from 7.2 GB)
  code/                       6 helper scripts + pip freeze
  results/                    traces and logs
  REBUILD_NOTES.md            this file
```

```bash
cp /mnt/backup_20261130/venv_robocasa.tar.gz /root/
cd /root && tar xzf venv_robocasa.tar.gz
source /root/venv_robocasa/bin/activate

for i in 1 2 3; do git clone https://github.com/ARISE-Initiative/robosuite.git && break; sleep 5; done
git clone -b feat-sim-system1-integration https://github.com/Lip404/VLA-project.git
git clone https://github.com/robocasa/robocasa.git
git clone https://github.com/robocasa-benchmark/Isaac-GR00T.git gr00t_robocasa
cd /root/robosuite && pip install -e . --no-deps --config-settings editable_mode=compat
cd /root/robocasa && pip install -e . --no-deps --config-settings editable_mode=compat
cd /root/gr00t_robocasa && pip install -e . --no-deps

python /root/VLA-project/scripts/setup/patch_eagle25_sdpa.py
mkdir -p /root/robocasa/robocasa/models/assets/_downloads
cp -r /mnt/backup_20261130/assets/_downloads/* /root/robocasa/robocasa/models/assets/_downloads/
python /root/extract_assets.py
python /root/VLA-project/scripts/setup/arrange_assets.py
mkdir -p /root/weights
cp -r /mnt/backup_20261130/weights/gr00t_n15_atomic /root/weights/
apt-get install -y xvfb libglew-dev libgl1-mesa-glx libglu1-mesa libosmesa6-dev
```

If the restored venv fails to import (`torch.cuda.is_available() == False`),
fall back to `pip install -r /mnt/backup_20261130/code/requirements_venv_robocasa.txt`.

## 3. Smoke checks

```bash
export MUJOCO_GL=glx
xvfb-run -a -s "-screen 0 1280x1024x24" python -u /root/smoke_env.py
```

Expected: `create_env` returns a robosuite env, and `reset()` returns an
`OrderedDict` of **32** observation keys (not an `(obs, info)` tuple).

```bash
ls assets/fixtures/cabinets/cabinet_panels | wc -l   # 63
du -sh /root/weights/gr00t_n15_atomic                # 7.1G
```

## 4. Evaluation

```bash
export MUJOCO_GL=glx
xvfb-run -a -s "-screen 0 1280x1024x24" python -u \
  scripts/eval/eval_system1_gr00t_n15_atomic.py \
  --checkpoint /root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000 \
  --env-name PickPlaceCounterToCabinet \
  --n-episodes 5 --max-steps 750 --replan-steps 5 --denoising-steps 4 \
  --device cuda --output-trace /root/trace_run.jsonl
```

`python -u` is mandatory, the eval script does not flush its prints.

Measured reference points:

| setting | result |
| --- | --- |
| canonical instruction, 1 episode | success, 304 steps |
| free-form clause injected, 1 episode | success, 541 steps (+78 % steps) |
| 5-episode baseline | 0.80 (4/5), steps 280/184/203/750/197, 12 min total |

## 5. Checkpoint contract

Read from `experiment_cfg/metadata.json`:

* three cameras, 256x256, 20 fps: `robot0_eye_in_hand`,
  `robot0_agentview_left`, `robot0_agentview_right`
* state, 16 dims: `base_position`(3), `base_rotation` quat(4),
  `end_effector_position_relative`(3), `end_effector_rotation_relative` quat(4),
  `gripper_qpos`(2)
* action, 12 dims in normalised space: `base_motion`(4), `control_mode`(1),
  `end_effector_position`(3), `end_effector_rotation` axis-angle(3),
  `gripper_close`(1)
* `embodiment_tag = "new_embodiment"`, data config `panda_omron`,
  action horizon 16, 4 denoising steps, task horizon 750

`robocasa main` is required: `utils/dataset_registry.py` (task sets) and
`utils/groot_utils` (the gym wrapper producing `video/state/annotation` keys)
only exist there. The docs' `scripts/run_eval.py` lives in the GR00T fork, not
in robocasa.

## 6. Asset source and the layout trap

Upstream `download_kitchen_assets.py` pulls six zips from `utexas.box.com`,
which is unreachable from rented GPU regions. The same files exist on the HF
mirror:

* dataset `robocasa/robocasa-assets`: `textures.zip`,
  `generative_textures.zip`, `fixtures.zip`, `objaverse.zip`,
  `aigen_objs.zip` (~9.9 GB compressed)
* dataset `nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF`:
  `fixtures_lightwheel/*.zip`, `objects_lightwheel/*.zip` (86 files)

The Box zips carry a `fixtures/` and `lightwheel/` wrapper level, the HF zips
do not. After extraction fixture categories land at `assets/<category>/` and
object categories at `objects/<category>/`, while robocasa resolves them under
`assets/fixtures/<category>/` and `objects/lightwheel/<category>/`.
`arrange_assets.py` merges them, comparing conflicting files byte by byte
and printing real differences as `DIFFER conflict:`.

`extract_assets.py` deliberately has **no** "already exists, skip" guard:
`fixtures.zip` and the 17 lightwheel category zips were previously swallowed
whole, leaving `cabinet_panels` at 12 entries instead of 63.

## 7. Known pitfalls

1. **Rendering is CPU-only.** No `libEGL_nvidia.so` in this image, so EGL
   offscreen rendering cannot work. `robosuite/binding_utils.py` hard-codes EGL
   unless `MUJOCO_GL` is `osmesa` or `glx`, and silently rewrites other values
   to `egl` when `GPU_RENDERING` is on. Only `MUJOCO_GL=glx` + `xvfb-run` works;
   osmesa segfaults.
2. **Never install flash-attn.** Wheels need glibc >= 2.32 (image is 2.31) and
   a half-installed package breaks `import transformers` globally. Use
   `patch_eagle25_sdpa.py` (SDPA).
3. **`robosuite` from source, not PyPI.** PyPI tops out at 1.5.2, which lacks
   the `load_model_on_init` kwarg current robocasa passes in.
4. **`pip install -e . --no-deps` for all three repos.** Without `--no-deps`,
   robocasa's editable install re-resolves its loose requirements and
   downgrades the pins gr00t needs (`gymnasium` 1.0.0 to 0.29.1, `protobuf`
   3.20.3 to 3.19.6, `tianshou` 0.5.1 to 0.4.10, `av` 12.3.0 to 17.1.0).
5. **`huggingface_hub` must stay < 1.0.** diffusers 0.30.x still calls
   `resolve_revision`, removed in hub 1.x.
6. **tuna PyPI mirror is broken** for `albumentations==1.4.18`,
   `huggingface_hub<1.0` and build-isolation `setuptools` (`from versions: none`).
   Two config files are usually present (`/root/.pip/pip.conf`,
   `/root/.config/pip/pip.conf`); move both away, then
   `pip config set global.index-url https://pypi.org/simple/`. Aliyun resolves
   metadata but stalled mid-wheel once, so keep it as a fallback only.
7. **huggingface.co itself is unreachable** (only `hf-mirror.com` works), and
   the mirror does not honour tokens (`/api/whoami-v2` returns 401). Auth is
   not the way in; rate limiting is per exit IP.
8. **IPv6 is blocked.** Anonymous `snapshot_download` raises 429 with the IPv6
   address named, and every retry rescans all file metadata, so the 86 small
   packages never finish. Fix: patch `socket.getaddrinfo` to keep only
   `AF_INET`, then fetch file by file with `curl -Lf -4` and skip complete
   files (`download_hf_data.py`).
9. **`git clone` may stall or die on TLS** (`GNU TLS recv error (-54)`) or
   hang at 72 KB with only `.git` present. Retry in a loop; if it keeps
   failing, use `--depth 1` or download the tarball from
   `codeload.github.com` and extract with `--strip-components=1`. The same
   region behaves differently on different instances.
10. **`xvfb`, `libglew`, `mesa` come from apt, not from the venv.** A restored
    venv alone cannot run `xvfb-run`.
11. **`py-spy` is unusable** in this container (no ptrace, `/proc/<pid>/exe`
    missing).
12. **Netdisk quirks.** The docs claim A100 instances do not support the
    personal netdisk, but `/mnt` is in fact mounted (5 GB free, expandable;
    55 GB after purchase). On that FUSE mount `ls -l` reports 0 for new files
    and `du -sh` always shows 0, so trust `df -h /mnt` for usage and `wc -c`
    for file contents. Symlinks are not supported, copy for real.
13. **Netdisk data is lost on unpaid balance.** The 21 GB backup lives in the
    paid quota; keep the account in credit.

## 8. One episode, start to finish (server + client)

```bash
export MUJOCO_GL=glx
cd /root/gr00t_robocasa && xvfb-run -a -s "-screen 0 1280x1024x24" python - <<'PY'
import threading, time
from gr00t.experiment.data_config import DATA_CONFIG_MAP
from gr00t.model.policy import Gr00tPolicy
from gr00t.eval.robot import RobotInferenceServer
from gr00t.eval.simulation import (
    SimulationInferenceClient, SimulationConfig, MultiStepConfig, VideoConfig,
)

CKPT = ("/root/weights/gr00t_n15_atomic/gr00t_n1-5/foundation_model_learning/"
        "target_posttraining/atomic_seen/checkpoint-60000")
dc = DATA_CONFIG_MAP["panda_omron"]
policy = Gr00tPolicy(
    model_path=CKPT,
    modality_config=dc.modality_config(),
    modality_transform=dc.transform(),
    embodiment_tag="new_embodiment",
    denoising_steps=4,
)
threading.Thread(target=RobotInferenceServer(policy, port=5555).run, daemon=True).start()
time.sleep(2)

client = SimulationInferenceClient(host="localhost", port=5555)
cfg = SimulationConfig(
    env_name="robocasa/PickPlaceCounterToCabinet",
    split="target",
    n_episodes=1,
    n_envs=1,
    video=VideoConfig(video_dir=None),
    multistep=MultiStepConfig(n_action_steps=16, max_episode_steps=750),
)
name, succ = client.run_simulation(cfg)
print("env:", name, "success:", succ)
PY
```

## 9. Open items

1. System2 base model `Qwen/Qwen2-VL-2B-Instruct` (~4 GB) not downloaded yet.
   Needs a `pull_qwen.py` following the `download_hf_data.py` IPv4 recipe, target
   `/root/weights/Qwen2-VL-2B-Instruct`.
2. System2 LoRA weights still exist only on the Mac
   (`weights/system2_subtask_lora/`), not uploaded, so the closed loop has
   never run end to end.
3. Offline instruction capture (`capture_robocasa_atomic_instructions.py`) not
   run; 17 of 18 catalog entries still have `canonical_instruction: null`.
4. Only one episode each for canonical vs free-form injection, so the +78 %
   step cost needs more samples before it can be claimed.
5. The canonical episode's trace was overwritten by the injection run; only
   `eval1.log` survives, the probes are inside
   `trace_baseline5_backup.jsonl` episode 1.

## 10. Machine and billing

matpool. Region 2 (RTX 4090 24 GB, 2.20 CNY/h) retired. Region 16
A100-PCIE-40GB, 12 vCPU, 90 GB RAM, 200 GB system disk, driver 610.57.04 /
CUDA 13.3.
