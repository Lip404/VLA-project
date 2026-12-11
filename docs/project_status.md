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

### ✅ Colab verification of the evaluation infrastructure (2026-12-11, T4)

- `pytest` 140 passed in the pinned env; official horizons read correctly (OpenCabinet 1050, DeliverStraw 2550, CuttingToolSelection 1200)
- `check_task_chains.py`: all five chains build, sentences and stage predicates correct at reset. The first drawer-side computation was wrong on 2/5 seeds; fixed in `1596972` (drawer frame), now 5/5
- DeliverStraw spawns the robot in front of the drawer (lateral offset 0.005-0.045 m) while OpenDrawer trains it 0.46-0.72 m to one side: the stage-1 start state is already off the atomic distribution, and the left/right word is ill defined there
- `probe_atomic_task.py` OpenCabinet with official settings (1050 steps, 16-action chunks): 3/3
- Grid runner smoke test (CuttingToolSelection, seed 0): resume works, results and state logs written. A1 (composite sentence) moved no tool in 1200 steps; A3 official put the correct knife on the counter in 260 steps (relaxed success, strict failure because the template says "counter", not "cutting board")

### ✅ P0 atomic baseline reproduced (2026-12-11)

`configs/experiments/p0_baseline.json`: 18-task checkpoint `atomic_seen/checkpoint-60000`, target kitchens, robocasa 1.0.1 horizons, 16-action chunks, seeds 0-9, one rep, Colab T4.

| Task | Ours (n=10) | 95% Wilson CI | Paper, Table 11 (n=30) |
| --- | --- | --- | --- |
| OpenDrawer | 0.80 | [0.49, 0.94] | 0.70 |
| PickPlaceCounterToCabinet | 0.70 | [0.40, 0.89] | 0.63 |
| PickPlaceDrawerToCounter | 0.60 | [0.31, 0.83] | 0.50 |

Every paper value lies inside our interval, so the evaluation setup is accepted. Ours is 7-10 points higher on all three: chance at n=10, or the 1.5x longer horizons of robocasa 1.0.1 if the paper used 1.0 budgets; state the version when comparing. Naive independent-stage ceilings for the four covered composites: CuttingToolSelection ~0.60, DeliverStraw ~0.48, StackBowlsCabinet and CategorizeCondiments ~0.49.

Cost on a Colab T4: the 30 episodes took about 100 minutes (~3.4 min per episode, ~0.5 s per step); a failed composite episode (1200-2550 steps) takes 10-20 minutes.

Results: Google Drive `VLA-assets/outputs/grids/p0_baseline/` (one json and one `.states.jsonl` per episode, plus `config.json`; each record carries the git commit it ran on) and the log `VLA-assets/p0.log`. Not in git.

### ✅ P0 composite baseline reproduced (2026-12-11, Runpod RTX 4090)

`configs/experiments/p0_composite.json`: `composite_seen/checkpoint-60000` on its own composite instruction (C1), target kitchens, robocasa 1.0.1 horizons, 16-action chunks, seeds 0-9. Its metadata matches the 18-task checkpoint's contract (`new_embodiment`, same video / state / action keys), so it is marked verified in `vla/paths.py`.

| Task | Ours (n=10) | 95% Wilson CI | Paper, Table 11 |
| --- | --- | --- | --- |
| StackBowlsCabinet | 0.90 | [0.60, 0.98] | 0.83 |
| DeliverStraw | 0.20 | [0.06, 0.51] | 0.03 |

StackBowlsCabinet matches. DeliverStraw is higher than the paper (2/10 vs about 1/30), not significant at n=10; the 1.5x horizons of robocasa 1.0.1 plausibly help long composites most. Against the naive independent-stage ceilings of oracle chaining with the atomic checkpoint (~0.49 and ~0.48), end-to-end training wins clearly on StackBowlsCabinet and loses on DeliverStraw. Stage watching undercounts C1: in the successful DeliverStraw episode the straw went straight into the cup, so the "straw on counter" stage never fired.

Speed on the 4090: a 2550-step episode takes 80-110 s (~0.035 s per step), several times a Colab T4. GPU utilisation stays near 1% and CPU near one core during a run, so episodes in parallel are the next throughput gain. Importing torch/gr00t/robocasa from the network volume takes 60-80 s once per process.

Results: Runpod network volume `vla-project`, `/workspace/outputs/grids/p0_composite/` (not in git).

### ⏳ Next

The plan, phases and decision rules are in `docs/research_plan.md`. P0 is complete. Immediately:

1. P3 pilot `configs/experiments/p3_oracle_chains_18.json` on the 4090 (A1 / A3 / A3e / C1 on the four composites the 18-task checkpoint covers); cheap at the measured speed
2. P1: fetch `lifelong_phase1`, confirm its contract from the printed metadata, ~20 episodes per needed atomic task
3. Run episodes in parallel on one GPU; seed variance (reps > 1)

## Local backup of historical experiment data

Raw logs and outputs from the 2026-12-03 System-1 probing are not in this repository. They are kept on the author's Mac only, at `~/VLA_backup/old_stuff_20261208`:

- `logs_20261203/`: probe and baseline logs (`probe_*.log`, `loop_check.log`, `restock_two_stage.log`, ...)
- `outputs_20261203/`: per-task `probe_*.jsonl` traces and the `views/` camera frames
- `on_card_20261203/`: the on-card capture and baseline scripts
- `pre_gr00t_planner/README.md` and `download_aigen_objs.py` (a resumable asset downloader)

The conclusions drawn from them are in `docs/system1_limitations.md` and `docs/gr00t_setup_notes.md`. This copy is not backed up elsewhere.
