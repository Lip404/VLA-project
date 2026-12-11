# Project status

### ✅ System 2 and data pipeline

- ✅ Frame export, offline subtask annotation, train/val split: `scripts/data/01_...` to `05_...` (see `docs/data_pipeline.md`)
- ✅ LoRA SFT of the Qwen2-VL subtask planner: `scripts/train/train_system2_planner_lora.py`
- ✅ Planner runtime: `vla/system2/qwen2vl_lora_planner.py`; offline scoring: `scripts/eval/eval_system2_planner_offline.py`

### ✅ Simulator environment verified (developed on `feat-sim-system1-integration`, merged into `main` 2026-12-11)

- ✅ `robocasa_env` conda environment built, robosuite 1.5.2 + robocasa 1.0.1 installed as editable packages
- ✅ ~23 GB of kitchen assets downloaded (textures, generative textures, fixtures, objaverse, aigen objects, lightwheel objects)
- ✅ `create_env` + `env.reset()` verified working (see `docs/robocasa_control_facts.md`)
- ✅ Camera rendering verified at 128 × 128 and 256 × 256 through `scripts/sim/check_render.py`

### ✅ System-1 GR00T N1.5 verified (developed on `feat-sim-system1-integration`, merged into `main` 2026-12-11)

Checkpoint: `atomic_seen/checkpoint-60000` (located by `vla.paths.gr00t_ckpt()`)
(7.2 GB in two shards, 550 M DiT parameters). Contract: three 256×256 views,
16-D state, 12-D action, horizon 16, 4 denoising steps, `panda_omron`.

- ✅ Adapter runs on one A100-40GB with `MUJOCO_GL=egl`; GPU memory settles at ~11.4 GB per run
- ✅ flash-attn removed and replaced by PyTorch SDPA through three in-package edits — see `docs/gr00t_setup_notes.md` §7 pitfall 14 (reinstalling gr00t discards them)
- ✅ Closed loop reaches **3/3** on `PickPlaceCounterToCabinet` and re-checks at 2/3 on a later run
- ✅ Instruction catalog captured: **18/18** atomic_seen tasks resolved to their official phrasing (`configs/atomic_instruction_catalog.json`, schema v3, per-task `capture_status` plus observed variants)
- ✅ Capability boundary measured with `scripts/sim/probe_atomic_task.py`: **in-list tasks 2/3–3/3, out-of-list tasks 0/3** — see `docs/gr00t_setup_notes.md` §13
- ❌ Out-of-list composite tasks do not work and cannot be made to work by rewording: `SetupFrying` 0/1 (pan never moved), `RestockPantry` 0/3 as shipped and 0/1 when hand-split per object, `PanTransfer` 0/3, `TurnOnStove` 0/3

### 🗄️ Previous System-1: heuristic execution (removed)

A hand-coded skill executor (PickObject, PlaceObject, NavigateTo, OpenSingleDoor, CloseSingleDoor) was the first System-1. It was replaced by the frozen GR00T policy because it could not generalise past the layouts it was tuned on (`PlaceObject` worked on 1/4 seeds) and had no language conditioning. The code was deleted in the refactor; it remains in git history before the `refactor/cleanup` branch. The measurements it produced are kept in `docs/robocasa_control_facts.md`.

### ✅ Evaluation infrastructure (on `feat-eval-infra`, 2026-12-11; untested on the GPU box)

- ✅ Official budgets: per-task horizon from robocasa's registry and whole 16-action chunks (`vla/sim/horizons.py`), the defaults of every script. Earlier runs used 750 steps and 5-action replanning and are not comparable with the paper
- ✅ Upstream PrepareCoffee success check applied as `scripts/setup/patches/robocasa-fixes/0001-*.patch` by both setup scripts
- ✅ GR00T checkpoint registry (`vla/paths.py`) and `scripts/setup/fetch_gr00t_checkpoint.py`; only `atomic_seen` is verified
- ✅ Instruction templates of all 65 atomic tasks (`configs/atomic_instruction_templates.json`); all 18 captured sentences match their template
- ✅ Oracle sub-task chains for DeliverStraw, StackBowlsCabinet, CuttingToolSelection, CategorizeCondiments and the OpenDrawer probe (`vla/sim/task_chains.py`), checked without a policy by `scripts/sim/check_task_chains.py`
- ✅ Privileged-state log (`vla/sim/state_logger.py`) and resumable experiment grids with Wilson intervals and McNemar tests (`vla/eval/`, `scripts/eval/run_eval_grid.py`, `summarize_eval_grid.py`)
- ✅ System-2 data split by episode (`scripts/data/04_split_train_val.py`); the v1 split leaked 33 of 50 validation episodes

### ⏳ Next

The plan, phases and decision rules are in `docs/research_plan.md`. Immediately:

1. On Colab: `scripts/sim/check_task_chains.py --seeds 0,1,2 --check-side` (no policy)
2. P0 grid `configs/experiments/p0_baseline.json`; record seconds per episode and the spread over repeated seeds
3. P1: fetch `lifelong_phase1`, confirm its embodiment and data config from the printed metadata

## Local backup of historical experiment data

Raw logs and outputs from the 2026-12-03 System-1 probing are not in this repository. They are kept on the author's Mac only, at `~/VLA_backup/old_stuff_20261208`:

- `logs_20261203/`: probe and baseline logs (`probe_*.log`, `loop_check.log`, `restock_two_stage.log`, ...)
- `outputs_20261203/`: per-task `probe_*.jsonl` traces and the `views/` camera frames
- `on_card_20261203/`: the on-card capture and baseline scripts
- `pre_gr00t_planner/README.md` and `download_aigen_objs.py` (a resumable asset downloader)

The conclusions drawn from them are in `docs/system1_limitations.md` and `docs/gr00t_setup_notes.md`. This copy is not backed up elsewhere.
