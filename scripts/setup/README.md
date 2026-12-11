# scripts/setup

Two entry points. Pick one by situation, not by order.

| file | when | what it costs |
| --- | --- | --- |
| `restore_colab.sh` | a fresh Colab runtime, environment already packed on Drive | ~13 min |
| `install_colab.sh` | no packed environment exists — a true cold start | ~90 min |
| `runpod_bootstrap.sh` | a Runpod pod with the network volume at `/workspace` | ~45 min first time, ~5 min after |
| `patches/` | not called directly; `install_colab.sh` applies these to the gr00t tree | — |

## restore_colab.sh — the one you use every day

Colab wipes `/content` on every reconnect, so every session starts by getting
the working state back. This script does that in eight steps and is idempotent:
anything already present is skipped, so a half-finished run can simply be
re-run.

```python
from google.colab import drive; drive.mount('/content/drive')
```

```bash
git clone -q -b main \
  https://github.com/Lip404/VLA-project.git /content/VLA-project
bash /content/VLA-project/scripts/setup/restore_colab.sh
```

What it rebuilds, and where each piece comes from:

| step | content | source | size | time |
| --- | --- | --- | --- | --- |
| 1 | system libs (libEGL, libGL, …) | apt | — | 40 s |
| 2 | conda env | Drive `robocasa-env.tar.gz` | 3.7 GB → 7.9 GB | 3 min |
| 3 | gr00t + robocasa source trees | Drive `gr00t_stack.tar.gz` | 81 MB | 15 s |
| 4 | 3D assets + both checkpoints | Box / HuggingFace, **in parallel** | 23 GB + 15 GB | 6–8 min |
| 5 | `system2_subtask_lora` | Drive `system2_subtask_lora.tar.gz` | 33 MB | 2 s |
| 6 | this repo | GitHub | — | 15 s |
| 7 | render smoke test | — | — | 30 s |

The split is deliberate. Only step 2 cannot be re-derived from a public source —
that tarball is the product of an hour of dependency resolution — so it is the
only large thing kept on Drive. Steps 4 and 5 are re-fetched every session
because the download is faster than the alternative of storing 38 GB.

Steps 4's three downloads run concurrently because each is network-bound;
serialised, the same work takes about 12 minutes instead of 7.

## runpod_bootstrap.sh — Runpod pods

For long experiments: a pod keeps running with the browser closed and is not
reclaimed mid-run. Everything lives on a network volume mounted at
`/workspace`; the script links `/content -> /workspace` (the packed env
hardcodes `/content/robocasa-env`), downloads the three Drive files into the
layout `restore_colab.sh` expects, and runs `restore_colab.sh` unchanged.

Pod settings: Secure Cloud (network volumes require it), a GPU supported by
torch 2.7.1+cu126 (Ampere, Ada or Hopper: A40, A6000, L4, L40S, RTX 4090,
A100, H100 — not Blackwell: RTX 5090, RTX PRO, B200), Ubuntu 22.04 PyTorch
template, container disk >= 20 GB, and environment variable
`NVIDIA_DRIVER_CAPABILITIES=all` so the NVIDIA EGL library is present for
`MUJOCO_GL=egl`.

```bash
# first start: share the three Drive files as "anyone with the link"
git clone -q https://github.com/Lip404/VLA-project.git /workspace/VLA-project
bash /workspace/VLA-project/scripts/setup/runpod_bootstrap.sh \
    --env-url '<robocasa-env.tar.gz link>' \
    --stack-url '<gr00t_stack.tar.gz link>' \
    --lora-url '<system2_subtask_lora.tar.gz link>'

# every later start
bash /workspace/VLA-project/scripts/setup/runpod_bootstrap.sh
```

Write results under `/workspace/outputs` and start long runs with `nohup`.

## install_colab.sh — cold start only

Needed when there is no packed environment to restore, i.e. Drive is empty or
the pinned package set has to change. It builds the prefix env from Miniforge,
installs the pinned set, applies the three SDPA patches, downloads the assets
and checkpoints.

```bash
bash scripts/setup/install_colab.sh            # full build
bash scripts/setup/install_colab.sh --pack      # tar the env to Drive afterwards
```

It is sectioned and skippable (`--from N`), so a failure in one stage does not
force a rebuild of the ones before it. Read `docs/environment_reproduction.md`
first: it records why each version is pinned and which six things break if the
pins drift.

## patches/

Four files, applied by `install_colab.sh` step "gr00t 1.1.0 + three SDPA
patches". They are already-applied-safe: the script dry-runs each one forward
and reversed before touching the tree.

- `0001` lets the vendored radio model import without flash-attn
- `0002` makes the eagle backbone fall back to SDPA
- `0003` accepts SDPA for SigLIP and Qwen2 in eagle2-vl
- `robosuite-1.5.2-master-overlay.tar.gz` — 20 files that PyPI's 1.5.2 wheel
  lacks, notably the `load_model_on_init` call sites

## What was removed and why

Five scripts used to live here, all written for the rented matpool box:

`install_env.sh`, `download_hf_data.py`, `extract_assets.py`,
`arrange_assets.py`, `patch_eagle25_sdpa.py`.

They are gone because the Colab path made each one redundant. `install_env.sh`
hardcoded `/root`, matpool's Ubuntu 20.04 and `xvfb` + `MUJOCO_GL=glx`;
`install_colab.sh` replaces it and uses `MUJOCO_GL=egl`, which works on Colab
without a virtual display. The three asset scripts were replaced by robocasa's
own `python -m robocasa.scripts.download_kitchen_assets --type all`, which
fetches the same 11 GB from the same Box mirrors with no retry logic of our own.
`patch_eagle25_sdpa.py` was superseded by the four files in `patches/`, which
are reversible and version-checked where the Python rewriter was not.

They remain in git history if the matpool-era logic is ever needed again:
`git log --diff-filter=D -- scripts/setup/`.