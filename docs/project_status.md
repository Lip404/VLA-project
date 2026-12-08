# Project status and roadmap

### ✅ System 2 and data pipeline

- ✅ Frame export, offline subtask annotation, train/val split: `scripts/data/01_...` to `05_...` (see `docs/data_pipeline.md`)
- ✅ LoRA SFT of the Qwen2-VL subtask planner: `scripts/train/train_system2_planner_lora.py`
- ✅ Planner runtime: `vla/system2/qwen2vl_lora_planner.py`; offline scoring: `scripts/eval/eval_system2_planner_offline.py`

### ✅ Simulator environment verified (on `feat-sim-system1-integration` branch)

- ✅ `robocasa_env` conda environment built, robosuite 1.5.2 + robocasa 1.0.1 installed as editable packages
- ✅ ~23 GB of kitchen assets downloaded (textures, generative textures, fixtures, objaverse, aigen objects, lightwheel objects)
- ✅ `create_env` + `env.reset()` verified working (see `docs/robocasa_control_facts.md`)
- ✅ Camera rendering verified at 128 × 128 and 256 × 256 through `scripts/sim/check_render.py`

### ✅ System-1 GR00T N1.5 verified (on `feat-sim-system1-integration` branch)

Checkpoint: `atomic_seen/checkpoint-60000` (located by `vla.paths.gr00t_ckpt()`)
(7.2 GB in two shards, 550 M DiT parameters). Contract: three 256×256 views,
16-D state, 12-D action, horizon 16, 4 denoising steps, `panda_omron`.

- ✅ Adapter runs on one A100-40GB with `MUJOCO_GL=egl`; GPU memory settles at ~11.4 GB per run
- ✅ flash-attn removed and replaced by PyTorch SDPA through three in-package edits — see `docs/GR00T_SETUP_NOTES.md` §7 pitfall 14 (reinstalling gr00t discards them)
- ✅ Closed loop reaches **3/3** on `PickPlaceCounterToCabinet` and re-checks at 2/3 on a later run
- ✅ Instruction catalog captured: **18/18** atomic_seen tasks resolved to their official phrasing (`configs/atomic_instruction_catalog.json`, schema v3, per-task `capture_status` plus observed variants)
- ✅ Capability boundary measured with `scripts/sim/probe_atomic_task.py`: **in-list tasks 2/3–3/3, out-of-list tasks 0/3** — see `docs/GR00T_SETUP_NOTES.md` §13
- ❌ Out-of-list composite tasks do not work and cannot be made to work by rewording: `SetupFrying` 0/1 (pan never moved), `RestockPantry` 0/3 as shipped and 0/1 when hand-split per object, `PanTransfer` 0/3, `TurnOnStove` 0/3

### 🗄️ Previous System-1: heuristic execution (removed)

A hand-coded skill executor (PickObject, PlaceObject, NavigateTo, OpenSingleDoor, CloseSingleDoor) was the first System-1. It was replaced by the frozen GR00T policy because it could not generalise past the layouts it was tuned on (`PlaceObject` worked on 1/4 seeds) and had no language conditioning. The code was deleted in the refactor; it remains in git history before the `refactor/cleanup` branch. The measurements it produced are kept in `docs/robocasa_control_facts.md`.

### ⏳ Work-in-Progress / Todo

- ⏳ **Instruction folding onto the 18 atoms**: System2 emits free-form clauses; they must be mapped onto one of the 18 official phrasings before reaching GR00T. The catalog exists, the matcher does not
- ⏳ **Decide the long-horizon form**: with an atomic-only checkpoint, "one scene, two consecutive stages" is unreachable. Either compose atoms across scenes (with `NavigateKitchen` as the connective), or obtain a composite-trained checkpoint
- ⏳ Quantitative ablation study for hierarchical planning
- ⏳ Re-run the offline System2 evaluation after the `instr_exact` fix
- ⏳ Explain the `lora_crop` contradiction: `instr_exact` is 3.9 points higher than `lora` while `obj_match` is 8.7 points lower

## Roadmap

1. ✅ System-1 glue adapter: System-2 natural-language subtask → one folded official robocasa instruction (`scripts/sim/run_hierarchical_closed_loop.py`)
2. ✅ Real-simulator runtime: `env._check_success()` replaces the offline embedding completion judge
3. ✅ Frozen GR00T N1.5 executing inside RoboCasa (`atomic_seen/checkpoint-60000`)
4. Map System-2's free-form clauses onto the 18 official instructions — the matcher, not the catalog, is the missing piece
5. Pick the long-horizon form: compose atoms across scenes with `NavigateKitchen` as the connective, or obtain a composite-trained checkpoint
6. Iterate System-2 LoRA fine-tuning based on closed-loop bad-case traces
7. Run ablation experiments and collect quantitative simulation results
8. Write the project report

## Evaluation plan

### Evaluation Metrics (offline & simulation)

- Subtask planning accuracy (match reference subtask sequence)
- JSON parse success rate of planner output
- Task success rate in RoboCasa simulation (future)
- Instruction following completion rate
- Action sequence consistency

### Ablation Plan

- With / without subtask intermediate planning chain
- Different sliding window sizes for long video
- Prompt template variants for subtask decomposition
- Different cosine similarity thresholds (offline-only)

## Local backup of historical experiment data

Raw logs and outputs from the 2026-12-03 System-1 probing are not in this repository. They are kept on the author's Mac only, at `~/VLA_backup/old_stuff_20261208`:

- `logs_20261203/`: probe and baseline logs (`probe_*.log`, `loop_check.log`, `restock_two_stage.log`, ...)
- `outputs_20261203/`: per-task `probe_*.jsonl` traces and the `views/` camera frames
- `on_card_20261203/`: the on-card capture and baseline scripts
- `pre_gr00t_planner/README.md` and `download_aigen_objs.py` (a resumable asset downloader)

The conclusions drawn from them are in `docs/system1_limitations.md` and `docs/GR00T_SETUP_NOTES.md`. This copy is not backed up elsewhere.
