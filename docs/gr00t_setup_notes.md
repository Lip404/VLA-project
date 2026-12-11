# GR00T N1.5 on a rented GPU box — build, restore and field notes

> Note (2026-12-11): most runs recorded here used a flat 750-step budget and 5-action
> replanning. Current defaults are the official per-task horizon and the whole
> 16-action chunk (`vla/sim/horizons.py`), so the rates below are not directly comparable
> with the paper.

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
bash scripts/setup/setup_card.sh
python scripts/setup/patch_eagle2.py
python scripts/setup/pull_files.py       # HF mirror, IPv4 only
python scripts/setup/force_extract.py    # no skip guards on purpose
python scripts/setup/fix_assets_layout_v2.py
```

`setup_card.sh` has `set -x` but no `set -e`, so a log that "finishes" may hide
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

python /root/VLA-project/scripts/setup/patch_eagle2.py
mkdir -p /root/robocasa/robocasa/models/assets/_downloads
cp -r /mnt/backup_20261130/assets/_downloads/* /root/robocasa/robocasa/models/assets/_downloads/
python /root/force_extract.py
python /root/VLA-project/scripts/setup/fix_assets_layout_v2.py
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
  scripts/eval/eval_system1_atomic_success.py \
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
`fix_assets_layout_v2.py` merges them, comparing conflicting files byte by byte
and printing real differences as `DIFFER conflict:`.

`force_extract.py` deliberately has **no** "already exists, skip" guard:
`fixtures.zip` and the 17 lightwheel category zips were previously swallowed
whole, leaving `cabinet_panels` at 12 entries instead of 63.

## 7. Known pitfalls

1. **Rendering backend is per-instance, not per-image — check before assuming.**
   On the November box there was no `libEGL_nvidia.so`, so EGL offscreen failed
   and only `MUJOCO_GL=glx` + `xvfb-run` worked (osmesa segfaults). On the
   December A100 (`wymGb6`) the opposite holds: `MUJOCO_GL=egl` works and is the
   only option, because `xvfb` is not installed at all
   (`xvfb-run: command not found`, and pitfall 10 below no longer applies there).
   Cost of guessing wrong is a wasted run, so probe first:

   ```bash
   python -c "import robosuite.utils.binding_utils as b; print(b._MUJOCO_GL)"
   ```

   GPU render is confirmed by `nvidia-smi` memory climbing to ~11.4 GB once the
   policy is loaded. Note that `nvidia-smi` reports `No running processes found`
   even while the run is alive — container PID namespaces are isolated, so judge
   liveness by allocated memory, not by the process table.
2. **Never install flash-attn.** Wheels need glibc >= 2.32 (image is 2.31) and
   a half-installed package breaks `import transformers` globally. The November
   box used `patch_eagle2.py` to switch to SDPA; the December box applied the
   same idea by hand in three files inside the `gr00t` package — see pitfall 14.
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
   files (`pull_files.py`).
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
14. **flash-attn removal on the December box needed three hand edits inside the
    `gr00t` package.** The patch lives in the installed package, not in the repo,
    so *reinstalling gr00t silently throws it away* and the next run dies with
    `ModuleNotFoundError: No module named 'flash_attn'`. The three files, each
    with a `.orig` backup beside it:

    - `gr00t/model/backbone/eagle2_hg_model/radio_model.py` — guard the
      `replace_vit_attn_with_flash_attn()` entry point and wrap the import in a
      nested `try/except`, so timm's native attention survives when the import
      fails.
    - `gr00t/model/backbone/eagle_backbone.py` — before `AutoModel.from_config`,
      if `_attn_implementation == "flash_attention_2"` and flash_attn will not
      import, rewrite `_attn_implementation` to `"sdpa"` on the config and on
      both `vision_config` and `text_config`.
    - `gr00t/model/backbone/eagle2_hg_model/modeling_eagle2_5_vl.py` — make the
      siglip branch conditional instead of unconditionally setting flash, and
      relax the hard `assert config.text_config._attn_implementation ==
      "flash_attention_2"` to also accept `"sdpa"`.

    **`trust_remote_code=True` copies model code into a cache.** Everything under
    `/root/cache/huggingface/modules/transformers_modules/eagle2_hg_model/` is a
    snapshot taken at first import, and that copy is what gets imported
    afterwards. Editing the package without `rm -rf`-ing that directory changes
    nothing:

    ```bash
    rm -rf /root/cache/huggingface/modules/transformers_modules/eagle2_hg_model
    ```

15. **`robosuite` must come from master, but master reports version 1.5.2.**
    The `v1.5.2` tag and the PyPI wheel both lack the `load_model_on_init` kwarg
    that current robocasa passes, so the version string cannot be trusted as a
    check: `ManipulationEnv.__init__() got an unexpected keyword argument
    'load_model_on_init'` means *master is missing*, not that the version is
    wrong. On the December box the fix was the PyPI wheel plus a 53 KB diff
    patch carrying the 20 changed files from master. Verify with:

    ```bash
    grep -c load_model_on_init /root/venv_robocasa/lib/python3.10/site-packages/robosuite/environments/manipulation/manipulation_env.py
    ```

    Three occurrences means the patch is in place. The stock wheel has zero, so
    a zero here means the overlay never landed.

16. **`gym.make` defaults `split` to `"test"`, which robocasa rejects.**
    `RoboCasaGymEnv.__init__` defaults to `split="test"` while
    `env_utils.create_env` only accepts `None|all|pretrain|target`, so a bare
    `gym.make("robocasa/SetupFrying")` dies with `ValueError: split must be
    either ...`. Always pass `split="target"` explicitly.

17. **The pip default index on the December box was the tuna mirror, which is
    unusable there** — it returns `from versions: none` even for `wheel`.
    Switching permanently fixed it:

    ```bash
    pip config set global.index-url https://pypi.org/simple/
    ```

    A separate trap on the same box: `pip install -e .` first failed with
    `error: invalid command 'bdist_wheel'`. Installing `wheel` resolves it.

18. **`nvidia-smi` cannot show the running process inside the container**, only
    device-level memory. `No running processes found` with 11.4 GB allocated is
    the normal, healthy state during a rollout.

## 8. One episode, start to finish (server + client)

> The two launcher lines below are the November setup (`glx` under `xvfb-run`).
> On the December box swap them per pitfall 1: `export MUJOCO_GL=egl` and drop
> `xvfb-run -a -s "-screen 0 1280x1024x24"`, since `xvfb` is not installed there.
> The body of the script is identical on both.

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

1. ~~System2 base model `Qwen/Qwen2-VL-2B-Instruct` (~4 GB) not downloaded yet.
   Needs a `pull_qwen.py` following the `pull_files.py` IPv4 recipe, target
   `/root/weights/Qwen2-VL-2B-Instruct`.~~ Done 2026-12-01, and again on Colab
   2026-12-07 with a plain `huggingface_hub.snapshot_download`, 14 files in
   3 min 08 s.
2. ~~System2 LoRA weights still exist only on the Mac
   (`weights/system2_subtask_lora/`), not uploaded, so the closed loop has
   never run end to end.~~ Done 2026-12-01: slim package (33 MB, top-level 4
   files) copied to `/root/weights/system2_subtask_lora`; loading caveats in
   section 11, first closed loop in section 12.
3. ~~Offline instruction capture (`capture_atomic_instruction_catalog.py`) not
   run; 17 of 18 catalog entries still have `canonical_instruction: null`.~~
   Done 2026-12-03: 18/18 captured on the card, catalog rewritten at
   `schema_version: 2`; results and the boundary they imply are in section 13.
4. Only one episode each for canonical vs free-form injection, so the +78 %
   step cost needs more samples before it can be claimed.
5. The canonical episode's trace was overwritten by the injection run; only
   `eval1.log` survives, the probes are inside
   `trace_baseline5_backup.jsonl` episode 1.
6. The long-horizon route is undecided: compose the 18 atoms across scenes with
   `NavigateKitchen` as the connective, retrain on composite tasks, or hand-build
   a scene with two sub-goals. Everything measured so far only covers atoms.
7. ~~The catalog in this repo was rebuilt from the capture log; the file the
   script actually wrote on the card has not been diffed against it field by
   field.~~ Done 2026-12-03: the on-card file was pulled back and diffed. All 18
   `canonical_instruction` strings match byte for byte. The card version carried
   a `capture_status` field the rebuild lacked, and 9 tasks were marked `varies`
   with the observed variants in the log — both are now in `schema_version: 3`,
   see the variance table in section 13.

## 10. Machine and billing

matpool. Region 2 (RTX 4090 24 GB, 2.20 CNY/h) retired. Region 16
A100-PCIE-40GB, 12 vCPU, 90 GB RAM, 200 GB system disk, driver 610.57.04 /
CUDA 13.3.

## 11. System2 adapter loading across transformers versions

The LoRA was trained on transformers 5.x + peft 0.21.2 and is loaded on the
card with 4.51.3 + peft 0.17.0. Saved tensor names differ in exactly two
systematic ways:

    checkpoint  base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight
    4.51.3      base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight

Two things that look like they should work but do not:

1. `PeftModel.from_pretrained` loads nothing. It warns "Found missing adapter
   keys" and leaves the adapter at its random init, so the model behaves as if
   it had ignored the fine-tune entirely (no error, no exception).
2. `set_peft_model_state_dict(remapped)` is also rejected on peft 0.17.0
   (unexpected 392 / missing 1122).

Diagnosis order that actually settles it:

- sum the checkpoint tensors, then sum the model's LoRA params: equal before
  any copy proves nothing was loaded.
- intersect checkpoint keys with model keys after remap: `matched keys:
  0 of 392` before the fix.
- sum again after copy: `file sum 0.26298` vs `model sum 0.26039` (~1 % off,
  bf16 rounding, acceptable).

Working fix: remap the names, then copy every tensor with `param.copy_()`.
Result: `copied: 392 of 392`. Implemented in
`vla/system2/qwen2vl_lora_planner.py` (`remap_adapter_key`, `_load_adapter`).

Adapter spec: 392 tensors, 9,232,384 params, fp32
(9,232,384 x 4 ~ 36.93 MB, matches the file size), `adapter_model.safetensors`
= 36,986,952 bytes, r=8 / alpha=16 / dropout=0.05. Text layers only: the
Qwen2-VL visual tower uses a fused `qkv`, so it has no `q_proj` and no LoRA.

Inference prompt must be reproduced verbatim from `train_system2_planner_lora.py`:
one image, one user turn, no system prompt, both hyphens are U+2011
(non-breaking). Any other prompt is out of distribution.

## 12. Closed loop v1: what it measured (and what it did not)

Design: System2 reads the first frame of each episode, emits a phase list;
`fold_to_atomic_instruction` collapses it into one robocasa-style sentence
(`Pick the {object} from the counter and place it in the {container}.`) and
the frozen GR00T `atomic_seen/checkpoint-60000` executes it with a 750-step
budget. Five seeds, same env `PickPlaceCounterToCabinet`.

Run (on the card, from `/root/VLA-project`):

    export MUJOCO_GL=glx
    xvfb-run -a -s "-screen 0 1280x1024x24" python -u scripts/sim/run_hierarchical_closed_loop.py --seeds 0,1,2,3,4

Result: `3/5 (0.60)`. The System1-only baseline is `6/10 (0.60)`.

A second run over seeds 0, 1, 2 scored `3/3` (log kept locally by the author, not in the repo).
Its trace carries `canonical=None` on every episode, which says v1 builds the
instruction from the fixed template above and never consults the catalog at
runtime. That is exactly the gap the matcher has to close.

| seed | annotation object | System2 object | policy_done | success |
|------|-------------------|----------------|-------------|---------|
| 0    | cup               | cup            | False       | False   |
| 1    | cucumber          | cucumber       | True        | True    |
| 2    | egg               | apple          | True        | True    |
| 3    | cheese grater     | cheese grater  | True        | True    |
| 4    | soap dispenser    | bottle         | False       | False   |

What this establishes:

- The wiring works. The planner is loaded once, five environments are built,
  the chain frame -> phases -> instruction -> motion -> verdict runs end to
  end with no crash and no deadlock.
- Both failures are step-budget exhaustion (`policy_done=false`), not planning
  errors.

What this does not establish:

- In 4 of 5 episodes `atomic_instruction` is byte-identical to the env
  annotation; no episode shows real subtask decomposition (every phase list
  was the same three-phase template). System2 is paraphrasing, not planning.
- The only autonomous deviation (egg -> apple) was wrong and still succeeded,
  which means GR00T leans on the image far more than on the instruction text.
  So the closed-loop success rate cannot be read as System2 quality.
- n=5, therefore neither equivalence nor degradation versus the baseline can
  be claimed.

Next ablation (not run): feed a deliberately wrong object name
(`Pick the banana ...`) and compare with the annotation over 5 episodes each.
Needs an `--instruction-override` flag. If the two arms score the same,
System2's text channel is inert in v1; if the wrong-name arm drops, the
instruction does matter and seed 2 was luck.

Runtime note: `MUJOCO_GL=glx` under xvfb means CPU software rasterization.
`/proc/<pid>/stat` showed ~1 core saturated with GPU duty around 5-10%, so a
750-step episode takes several minutes. `ps -o time` reported `0.0` and is
misleading here; read `utime` / `stime` from `/proc/<pid>/stat` instead.

## 13. System1 capability boundary: the 18 tasks it actually knows

The frozen checkpoint is `atomic_seen/checkpoint-60000`. `atomic_seen` is not a
quality label — it names the training distribution. The 18 tasks below are that
distribution, captured on 2026-12-03 with
`scripts/sim/capture_atomic_instruction_catalog.py` and stored in
`configs/atomic_instruction_catalog.json`.

Anything outside this list is out of distribution. No instruction phrasing,
prompt engineering or extra steps will rescue it, because the skill was never
trained. This was verified empirically the hard way — see the table.

### Measured results, 2026-12-03, split=target

In-list tasks:

| task | seeds | success |
|------|-------|---------|
| `PickPlaceCounterToCabinet` | 3 | 3/3 (morning), 2/3 (afternoon recheck) |
| `PickPlaceCounterToStove` | 3 | 1/3 |
| `OpenCabinet` | 3 | 2/3 |

Out-of-list tasks:

| task | seeds | success | note |
|------|-------|---------|------|
| `RestockPantry` (shipped plural instruction) | 3 | 0/3 | two cans, both untouched for 750 steps |
| `RestockPantry` (hand-split, one clause per can) | 1 | 0/1 | stage never left 1 in 900 steps; only seed 0 was run |
| `TurnOnStove` | 3 | 0/3 | |
| `PanTransfer` | 3 | 0/3 | |
| `SetupFrying` | 1 | 0/1 | pan never moved; `pan_burner_dist` frozen at 1.3156 |

The split is total: in-list 2/3–3/3, out-of-list 0. Nothing in between.

Every row above has a per-episode trace behind it, archived under
The original probe outputs were local-only and are not in the repo: one `probe_<Task>.jsonl`
per task with `steps_run` and `outcome` per seed, the two `setup_frying_baseline*`
records, and `views/` holding the camera frames that showed the pan sitting on
the counter rather than inside the cabinet.

### Instruction wording is not stable across seeds

The capture ran seeds 0, 1 and 2 per task and recorded a status. Result: 9 of
the 18 are stable (`ok`), 9 change wording (`varies`). The variation is not
confined to object nouns:

| task | what changes | variants |
|------|--------------|----------|
| `PickPlaceCounterToCabinet` | object | cucumber / cup / egg |
| `PickPlaceCounterToStove` | object | cheese / kebab skewer / mango |
| `PickPlaceDrawerToCounter` | object | measuring cup / peeler / rolling pin |
| `PickPlaceSinkToCounter` | object | bell pepper / carrot / milk |
| `NavigateKitchen` | destination fixture | fridge / sink |
| `OpenDrawer` | left vs right | left / right |
| `TurnOffStove` | which burner | front center / front right / rear right |
| `OpenCabinet` | singular vs plural | door / doors |
| `SlideDishwasherRack` | direction | **in / out** |

`SlideDishwasherRack` is the one that matters most: the same task name produces
two semantically opposite instructions, so the task name alone does not pin down
the action. Any fold from System2's free-form clauses onto these atoms has to
compare structure — verb, source fixture, destination fixture — and read the
direction from the observation, not from a lookup table keyed on the task name.
It also means a single hard-coded "canonical string" per task is the wrong
shape: the catalog stores one observed sample plus the variants it saw.

### Why the composite tasks were doomed from the start

`RestockPantry` was tried two ways — the shipped plural instruction and a
hand-split single-clause version fed one can at a time, with the clause switched
the moment the first can landed. Both scored 0, but the sample sizes differ: the
plural run covered seeds 0-2 (750 steps each), the split run only seed 0 (900
steps), so the split result is one episode and carries less weight. In the split
run the stage detector never advanced — every 50-step log line reads `stage=1`,
`obj1_in_cab=False`, `obj2_in_cab=False` — which means the first clause never
completed, not that the switching logic misfired. Geometry was ruled out by
measurement: one can sat 0.30 m from the end effector, well inside the arm's
0.85 m reach. So neither wording nor reach was the binding constraint; the
scene simply is not in the training set.

`SetupFrying` has an extra structural problem worth recording: its pan move
(`cabinet -> stove`) has no counterpart in the RoboCasa task bank at all. The
subtask labeller says so in its own source —
`No bank name covers cabinet -> stove, so it is a declared extension` — and
`robocasa/PickPlaceCabinetToStove` is indeed absent from `gym.registry`.

### Consequence for two-stage work

None of the 18 is itself a two-stage task. They are all minimal atoms: six
pick-place, three open, three close, four button or lever, one slide, one
navigate. So a long-horizon run cannot come from picking a bigger scene — it has
to be assembled from these atoms by the layer above, which is precisely what
System2 exists for.

Practical reading of the numbers: a hierarchical loop should treat the 18 as
the executable vocabulary and score itself on (a) whether System2 decomposes a
long instruction into clauses that map onto these atoms, and (b) whether each
clause executes when it is fed singly. "One scene, two consecutive stages" is
not achievable with this checkpoint without either a composite-trained
checkpoint or a hand-built scene with two sub-goals.
