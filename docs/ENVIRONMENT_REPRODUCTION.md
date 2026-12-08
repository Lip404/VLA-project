# Environment reproduction — from the rented A100 to Colab

This document exists because the machine the project was built on is being
retired. Everything below was captured from that machine on 2026-12-03 before it
was released, so that the environment can be rebuilt elsewhere without guessing.

**Verification status.** The versions, patches and paths in sections 1–4 are
measured facts, read off the running box. The install procedure in sections 5–7
is **not yet verified on Colab** — it is a plan derived from those facts. Treat
the first run on a new platform as an experiment, and work through section 8 in
order before trusting anything.

## 1. The source machine, as measured

| item | value |
|------|-------|
| OS | Ubuntu 20.04.3 LTS (Focal) |
| glibc | 2.31 |
| GPU | A100-PCIE-40GB, 40960 MiB |
| driver | 610.57.04, CUDA UMD 13.3 |
| `nvcc` | 11.8 (irrelevant — torch ships its own CUDA runtime, never compile against this) |
| python | 3.10.12, in `/root/venv_robocasa` |
| torch | 2.7.1+cu126, built against CUDA 12.6 |
| GPU memory per run | ~11.4 GB, measured on the closed loop |

Full dependency list: `docs/env_snapshot/pip_freeze_robocasa.txt` (the whole
venv) and `docs/env_snapshot/conda_myconda.txt` (the conda env). The versions
that actually matter, with why:

| package | version | why it is pinned |
|---------|---------|------------------|
| `torch` | 2.7.1+cu126 | gr00t 1.1.0 expects 2.7.x; cu126 matches the driver |
| `transformers` | 4.51.3 | the LoRA and the eagle2 backbone were built against this |
| `peft` | 0.17.0 | tensor names shift between peft versions (see GR00T_SETUP_NOTES §11) |
| `numpy` | 2.2.5 | robosuite/robocasa are on numpy 2.x here, not 1.x |
| `mujoco` | 3.3.1 | robosuite 1.5.2 expects this |
| `gymnasium` | 1.0.0 | **do not let anything downgrade it to 0.29.1** |
| `protobuf` | 3.20.3 | downgraded by robocasa's loose requirements, breaks gr00t |
| `tianshou` | 0.5.1 | same trap |
| `av` | 12.3.0 | same trap |
| `huggingface_hub` | 0.36.2 | must stay < 1.0 or diffusers 0.30.2 calls a removed API |
| `diffusers` | 0.30.2 | pinned with the hub |
| `robosuite` | 1.5.2 | pip wheel, plus the 20-file overlay in section 4 |
| `robocasa` | 1.0.1 | editable install from source |
| `gr00t` | 1.1.0 | editable install from source, plus the three patches in section 3 |

## 2. What is stored where

Nothing here is large enough to be inconvenient, except the two source trees and
the assets.

| artefact | where | size |
|----------|-------|------|
| dependency list, versions, patches | this repo (`docs/env_snapshot/`, `scripts/setup/patches/`) | ~160 KB |
| three gr00t source patches | `scripts/setup/patches/000{1,2,3}-*.patch` | 5 KB |
| robosuite master overlay (20 files) | `scripts/setup/patches/robosuite-1.5.2-master-overlay.tar.gz` | 53 KB |
| gr00t 1.1.0 source tree | `gr00t_stack.tar.gz` on the old box's CDN backup — **not in git**, 48 MB unpacked | 82 MB with robocasa |
| robocasa 1.0.1 source tree | same tarball, 51 MB unpacked | — |
| GR00T checkpoint `atomic_seen/checkpoint-60000` | was a symlink to `/mnt/backup_20261130/weights/gr00t_n15_atomic` | 7.2 GB |
| Qwen2-VL-2B-Instruct | symlink to `/mnt/backup_20261201/Qwen2-VL-2B-Instruct` | ~4 GB |
| `system2_subtask_lora` | symlink to `/mnt/backup_20261201/system2_subtask_lora` | 33 MB |
| kitchen assets (textures, objects, fixtures) | `/root/robocasa/robocasa/models/assets` | 23 GB |

`weights_tree.txt` in `docs/env_snapshot/` records that all three weight paths
were **symlinks into `/mnt`**, which is why the checksum sweep came back empty:
`find` does not follow symlinks. Nothing was lost, but it does mean the weights
lived on a separate volume from `/root`, and any snapshot of `/root` alone would
have looked empty.

## 3. The three gr00t patches

`flash-attn` cannot be installed on the old box (wheel needs glibc >= 2.32,
image has 2.31; source build needs a matching CUDA toolkit). The upstream
package asks for it unconditionally in three places, so all three are patched to
fall back to PyTorch SDPA:

| patch | file | what it changes |
|-------|------|----------------|
| `0001` | `gr00t/model/backbone/eagle2_hg_model/radio_model.py` | guard the `flash_attn` imports, make `replace_vit_attn_with_flash_attn()` a no-op warning instead of a crash |
| `0002` | `gr00t/model/backbone/eagle_backbone.py` | before `AutoModel.from_config`, if the config asks for flash and the import fails, rewrite `_attn_implementation` to `sdpa` on the config and on `vision_config` / `text_config` |
| `0003` | `gr00t/model/backbone/eagle2_hg_model/modeling_eagle2_5_vl.py` | siglip branch picks flash only if importable; the hard `assert` requiring flash on Qwen2 accepts `sdpa` too |

Apply from the gr00t source root:

```bash
cd /path/to/gr00t_robocasa
for p in .../scripts/setup/patches/000*.patch; do patch -p1 < "$p"; done
```

**A trap that costs a silent hour:** with `trust_remote_code=True`, transformers
copies model code into
`~/.cache/huggingface/modules/transformers_modules/eagle2_hg_model/` and imports
*that* copy. Editing the package without clearing the cache changes nothing:

```bash
rm -rf ~/.cache/huggingface/modules/transformers_modules/eagle2_hg_model
```

Reinstalling gr00t also discards the patches, because they live in the installed
package, not in the repo. Re-apply after any reinstall.

## 4. The robosuite overlay

`robosuite` from PyPI tops out at 1.5.2, and that tag lacks the
`load_model_on_init` kwarg that robocasa 1.0.1 passes. The old box was fixed by
installing the PyPI wheel and then **overwriting 20 files** with their master
versions — not with a diff, but with a tarball of the files themselves.

```bash
python -m pip install robosuite==1.5.2 --no-deps
tar -xzf scripts/setup/patches/robosuite-1.5.2-master-overlay.tar.gz \
    -C "$(python -c 'import robosuite,os;print(os.path.dirname(robosuite.__file__))')/.."
```

Verify afterwards — three occurrences means the overlay took. The stock PyPI
wheel has zero, so a zero here means the tarball landed in the wrong directory
(the usual cause is `$SITE` expanding to nothing because `import robosuite`
failed earlier):

```bash
grep -c load_model_on_init \
  "$(python -c 'import robosuite,os;print(os.path.dirname(robosuite.__file__))')/environments/manipulation/manipulation_env.py"
```

## 5. Why Colab must run Python 3.10, not Colab's own Python

Colab ships Ubuntu 22.04 with Python 3.11 or newer. The old environment is
Python 3.10.12 and that is not cosmetic: `mujoco` 3.3.1, `robosuite` 1.5.2,
`numba` 0.61.2, `torchcodec` 0.5 and `av` 12.3.0 all ship compiled extensions,
and the exact wheel set above was resolved for cp310. Forcing the same pins onto
3.11+ is where a rebuild usually fails, and the failure looks like a random
`ImportError` deep in robosuite.

So the plan is to install miniconda on Colab and create a 3.10 environment,
reproducing the source machine instead of adapting to the host. glibc 2.35 on
Colab is *newer*, which is harmless.

## 6. Install order

Run `scripts/setup/install_colab.sh` — it performs the steps below and is
idempotent enough to re-run after a runtime reset. The order matters:

1. `apt`: `libgl1 libegl1 libgles2 libglu1-mesa libsm6 libxext6 ffmpeg
   build-essential cmake` (the old box had exactly these; it had **no** `xvfb`)
2. miniconda + `conda create -n robocasa python=3.10`
3. `pip install torch==2.7.1 torchvision==0.22.1 --index-url .../cu126`
4. `pip install robosuite==1.5.2 --no-deps` + overlay (section 4)
5. robocasa 1.0.1 source, editable, `--no-deps`, then its requirements
   **without** letting pip re-resolve the five pinned packages (section 1)
6. gr00t 1.1.0 source, editable, `--no-deps`, then the three patches, then clear
   the transformers module cache
7. the project's own requirements
8. download weights and assets (section 7)
9. smoke tests (section 8)

Step 3 must come before 4–6, and every `pip install -e` must carry `--no-deps`,
or robocasa's loose pins downgrade `gymnasium`, `protobuf`, `tianshou` and `av`
and gr00t stops importing. That is pitfall 4 in `GR00T_SETUP_NOTES.md`.

## 7. Weights and assets

The checkpoint and the Qwen2-VL weights were symlinks into `/mnt`, i.e. restored
from the netdisk backup rather than downloaded from the internet. On Colab the
straightforward path is to keep a single tarball on Google Drive and untar it
into `/content/weights` each session, because Colab's local disk is wiped
between runtimes.

| item | source | note |
|------|--------|------|
| GR00T `atomic_seen/checkpoint-60000` | HuggingFace `robocasa/robocasa365_checkpoints`, subpath `gr00t_n1-5/foundation_model_learning/target_posttraining/atomic_seen/checkpoint-60000` | 7.6 GB, 8 files once `optimizer.pt` is excluded. `target_only/` and the 10p/30p variants sit beside it under similar names — filtering on `*atomic_seen*` picks the wrong one |
| Qwen2-VL-2B-Instruct | HuggingFace `Qwen/Qwen2-VL-2B-Instruct` | 7.2 GB, 14 files, flat repo root |
| `system2_subtask_lora` | Drive `VLA-assets/system2_subtask_lora.tar.gz` | 33 MB, self-trained, top-level 4 files. The only weight with no public copy |
| kitchen assets | Box, via `python -m robocasa.scripts.download_kitchen_assets --type all` | 11 GB compressed → 23 GB on disk; 60–88 MB/s from Colab, the fastest step of the whole restore |

huggingface.co is unreachable from mainland networks; `hf-mirror.com` works but
ignores tokens. On Colab the direct route works, so the mirror detour is
unnecessary there — but the assets are 23 GB, so budget the download time.

## 8. Verification order

Do not skip ahead. Each step isolates one layer, so a failure tells you which
layer is wrong.

1. `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` — expect `2.7.1+cu126 True`
2. `python -c "import robosuite, robocasa; print(robosuite.__version__, robocasa.__version__)"` — expect `1.5.2 1.0.1`
3. `grep -c load_model_on_init ...` — expect 3 in `manipulation_env.py` (0 means the overlay missed; section 4)
4. render check: `python scripts/sim/check_render.py` — writes three PNGs, proves the GL backend works
5. `python -c "import gr00t"` then load the policy on one dummy batch — proves the three patches survived
6. `python scripts/sim/probe_atomic_task.py --env robocasa/OpenCabinet --seeds 0,1,2` — expect **2/3**; this is the cheapest end-to-end proof that the checkpoint, the instruction path and the simulator all agree
7. `python scripts/sim/run_hierarchical_closed_loop.py --seeds 0,1,2` — expect around 3/3 on `PickPlaceCounterToCabinet`

Step 6 doubles as the regression test: 2/3 on `OpenCabinet` is the number the old
box produced, so any deviation means the rebuild differs somewhere.

## 9. Migration risks, in order of likelihood

1. **Python 3.11 sneaking back in.** If Colab's default python is used instead of
   the conda 3.10 env, wheels for `numba` / `torchcodec` / `av` may not exist and
   pip falls back to building from source, which fails in ways that look
   unrelated. Check `python -V` inside the env before installing anything.
2. **A silent downgrade.** Any `pip install` without `--no-deps` on the three
   source trees can pull `gymnasium` 0.29.1 back in. Re-run
   `pip freeze | grep -E "gymnasium|protobuf|tianshou|^av=="` after step 7.
3. **Rendering backend.** The old box used `MUJOCO_GL=egl` and had no `xvfb`.
   Colab has `xvfb` installable and its EGL support varies by GPU generation. If
   EGL fails with `libEGL` errors, fall back to
   `xvfb-run -a -s "-screen 0 1280x1024x24"` with `MUJOCO_GL=glx`. This is
   pitfall 1 in `GR00T_SETUP_NOTES.md`: probe, do not assume.
4. **Disk.** 23 GB assets + 7.2 GB checkpoint + 4 GB VLM ≈ 35 GB. A free T4
   runtime has ~78 GB, so it fits, but only once — do not keep two copies.
5. **GPU memory.** One run needs ~11.4 GB. A T4 has 16 GB and will work but
   slowly; L4 24 GB is comfortable; A100 40 GB matches the old box exactly.
6. **Session loss.** Colab drops the runtime after idle time. Whatever writes
   checkpoints must write to Drive, not `/content`.

## 10. What was deliberately not carried over

- `nvcc` 11.8 — torch's bundled CUDA 12.6 runtime is what runs; the toolkit is
  never invoked.
- `xvfb` — absent on the old box, and `MUJOCO_GL=egl` covered it.
- The conda `myconda` env at `/root/miniconda3/envs/myconda` (8.1 GB) — it held
  the same packages as the venv plus conda bookkeeping; `conda_myconda.txt`
  records it if it ever needs rebuilding.
- The 23 GB of assets and both weight trees — downloadable, and they are the
  bulk of the disk.