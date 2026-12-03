# VLA-project

## VLA-Agent: Vision-Language-Action Embodied Agent

> Embodied AI agent for vision-language robot manipulation & long-horizon task planning, with supervised fine-tuning on subtask-annotated RoboCasa episode data.

## Project Overview

This repository builds a hierarchical embodied agent that follows natural language instructions for robot manipulation in the RoboCasa simulation environment.
We split the long-horizon task solving pipeline into two parts (System1 / System2 paradigm):

- **System2 (Hierarchical Planner)**: Given a high-level task instruction and visual video observation, decompose the long task into an ordered sequence of executable subtasks. Implemented using LoRA-finetuned Qwen2-VL.
- **System1 (Low-level Action Executor)**: Take one subtask instruction + three camera views + robot state, and predict a 12-D action chunk. Implemented as the frozen GR00T N1.5 `atomic_seen/checkpoint-60000` served through `scripts/sim/system1_gr00t_n15_atomic.py`.

> **Scope of System1**: this checkpoint is trained on exactly 18 RoboCasa atomic tasks. Anything outside that list scores 0 regardless of instruction wording — measured, not assumed. The list, the per-task official phrasing and the evidence are in `scripts/sim/robocasa_atomic_instruction_catalog.json` and `docs/GR00T_SETUP_NOTES.md` §13.

The backbone vision-language model we use is **Qwen2-VL**, and we build an offline VLM annotation pipeline to automatically generate subtask labels for RoboCasa episodes, then use these annotated data for multimodal supervised fine-tuning.

> **Important design note**: End-to-end VLA models struggle with long-horizon household manipulation tasks. Inspired by human cognitive process, we decouple high-level task decomposition (System-2) from low-level motor execution (System-1), instead of pursuing monolithic end-to-end policy.

## Key Features

- Qwen2-VL multimodal backbone: multi-frame video observation input, standardized inference wrapper with optional LoRA adapter loading
- Offline subtask annotation pipeline: automatically generate ordered subtask list for each RoboCasa episode
- Sliding-window PyTorch Dataset for long video episode sampling (`robocasa_dataset.py`)
- Data export, split & validation tools for RoboCasa simulation episodes
- Structured output parser for planner model JSON outputs
- LoRA supervised fine-tuning script for System-2 subtask planner
- **Offline rolling closed-loop replay evaluator** (`old_stuff/pre_gr00t_planner/planner_offline_replay.py`, archived): state-aware System-2 offline simulation framework
  > ⚠️ Warning: embedding-cosine-similarity-based subtask completion judge is **offline-only simulation logic**. This logic will be completely removed when connecting to real RoboCasa simulator; real subtask done flag shall come from simulator environment state, not VLM semantic inference.
- Configurable prompt template, trace log export for offline closed-loop evaluation
- **Frozen GR00T N1.5 System-1** (`scripts/sim/system1_gr00t_n15_atomic.py`): the `atomic_seen/checkpoint-60000` policy adapted to the `panda_omron` contract — three 256×256 camera views, 16-D state, 12-D action chunk with a 16-step horizon and 4 denoising steps. Runs on a single A100 with `MUJOCO_GL=egl`
- **Atomic capability probe** (`scripts/sim/sim_atomic_probe.py`): scores any RoboCasa env against the frozen policy over N seeds and reports the success count. This is what established that in-list tasks score 2/3–3/3 and out-of-list tasks score 0
- **Instruction catalog** (`scripts/sim/robocasa_atomic_instruction_catalog.json`): the 18 official task-description strings the checkpoint was conditioned on, captured on-card with `scripts/eval/capture_robocasa_atomic_instructions.py`. 9 of the 18 keep the same wording across seeds, 9 do not — including one task whose wording flips direction (`in` / `out`). Match on structure, not on the noun
- **Scene inspector** (`scripts/sim/dump_env_view.py`): resets any env, prints its object inventory and world geometry, and writes the three camera views to PNG — the cheap way to check a scene before spending GPU time on it
- **Real-simulator closed loop** (`scripts/sim/sim_closed_loop.py`): System2 plan → subtask-to-instruction fold → GR00T execution → `env.step`, with the episode verdict taken from `env._check_success()` instead of VLM inference
- **Two-stage loop over one scene** (`scripts/sim/sim_restock_two_stage.py`): splits a plural instruction into one clause per object and switches clause when a stage detector fires. Kept as the reference implementation of a stage detector, not as a working task — the scene it targets is out of distribution

## Environment & Dependencies

### 1. VLA training environment (`vla_env`)

```bash
# Create conda environment
conda create -n vla_env python=3.10
conda activate vla_env
# Install dependencies
pip install torch torchvision pillow
pip install transformers datasets peft accelerate
pip install tqdm sentence-transformers scikit-learn numpy
```

You can also recreate the environment from the backup yaml:

```bash
conda env create -f vla_env_backup.yml
```

### 2. RoboCasa simulation environment (`robocasa_env`)

The simulator is installed in a separate conda environment from the training one.

```bash
conda create -n robocasa_env python=3.10
conda activate robocasa_env

# IMPORTANT: always use `python -m pip`, never bare `pip`.
# On this machine bare `pip` resolves to the system Python 3.14 and silently installs
# packages into the wrong site-packages, which makes robosuite appear as a
# namespace package (robosuite.__file__ == None) and breaks env initialization.
python -m pip install -e ./robosuite --no-deps --config-settings editable_mode=compat
python -m pip install -e ./robocasa --no-deps --config-settings editable_mode=compat

# Download ~10 GB of kitchen assets (textures / fixtures / objects)
python ./robocasa/robocasa/scripts/download_kitchen_assets.py
```

Verification — both paths must point to the **inner** package directory and must never be `None`:

```bash
python -c "import robosuite, robocasa; print(robosuite.__file__); print(robocasa.__file__)"
```

Expected output:

```
.../VLA-project/robosuite/robosuite/__init__.py
.../VLA-project/robocasa/robocasa/__init__.py
```

After this check passes, run the environment smoke test in the next section.

## RoboCasa Simulator: Environment & Observation Schema

### Creating an environment

```python
from robocasa.utils.env_utils import create_env

env = create_env(
    env_name="PickPlaceCounterToCabinet",
    robots=["PandaOmron"],
    seed=0,
)
obs = env.reset()
```

Useful `create_env` arguments: `env_name`, `robots`, `seed`, `render_onscreen`, `camera_names`, `camera_widths`, `camera_heights`, `split`.

`camera_widths` / `camera_heights` accept a single integer that applies to all cameras, or a per-camera list aligned with `camera_names`.

### Smoke test: environment reset

This is the minimal check that the simulator is fully functional. Save it as a temporary script (e.g. `/tmp/check_env.py`) and run it inside `robocasa_env`:

```python
import robocasa
from robocasa.utils.env_utils import create_env

env = create_env(
    env_name="PickPlaceCounterToCabinet",
    robots=["PandaOmron"],
    seed=0,
)

obs = env.reset()
print("obs keys:", list(obs.keys()))
print("env reset success")
```

```bash
conda activate robocasa_env
python /tmp/check_env.py
```

Expected output ends with `env reset success`. First run may take 30 s – 2 min while the 23 GB asset tree is loaded.

### Observation keys (`obs` dict)

| Category | Key | Description |
| --- | --- | --- |
| Camera | `robot0_agentview_left_image` | Left agent view RGB |
| Camera | `robot0_agentview_right_image` | Right agent view RGB |
| Camera | `robot0_eye_in_hand_image` | Wrist / eye-in-hand RGB |
| Proprio | `robot0_joint_pos` | Joint positions |
| Proprio | `robot0_eef_pos` | End-effector position |
| Proprio | `robot0_eef_quat_site` | End-effector orientation |
| Proprio | `robot0_gripper_qpos` | Gripper joint positions |
| Object | `obj` / `obj_quat` | Object pose |
| Aggregated | `robot0_proprio-state` | Concatenated proprio vector |
| Aggregated | `object-state` | Concatenated object vector |

Image arrays are `(height, width, 3)`, `dtype=uint8`, and are **vertically flipped** by MuJoCo — reverse the first axis (`img[::-1]`) before saving or feeding into a VLM.

### Render sanity check

`scripts/debug/check_render.py` resets the environment, saves the three camera views as PNG files and prints the mean pixel value of each image, so you can tell at a glance whether rendering is black.

```bash
conda activate robocasa_env
```

```bash
mkdir -p outputs/render_check
```

```bash
cd outputs/render_check
python ../../scripts/debug/check_render.py
```

Run it from a directory you do not mind polluting: the three PNGs (`robot0_agentview_left_image.png`, `robot0_agentview_right_image.png`, `robot0_eye_in_hand_image.png`) are written into the current working directory. `outputs/` is gitignored, so this is a safe place.

A mean pixel value in the tens-to-~150 range means the scene renders correctly; a value near zero means a black frame.

**Camera resolution.** The default is `128 × 128`, which is too coarse for VLM input — the wrist view loses most of the grasp geometry. `scripts/debug/check_render.py` requests `256 × 256` via `camera_widths` / `camera_heights`:

```python
env = create_env(
    env_name="PickPlaceCounterToCabinet",
    robots=["PandaOmron"],
    seed=0,
    camera_widths=256,
    camera_heights=256,
)
```

Verified on this machine at two resolutions — near-identical mean pixel values mean the scene content is unchanged, only the sampling density is:

| Resolution | left / right / wrist mean pixel |
| --- | --- |
| 128 × 128 | 97.07 / 76.96 / 92.18 |
| 256 × 256 | 97.09 / 76.87 / 92.17 |

## RoboCasa Control Facts (verified on `PandaOmron`)

Everything below was measured on this machine inside `robocasa_env`; it saves re-discovering the same traps when a new task or robot is wired up.

| Fact | Behaviour |
| --- | --- |
| Action vector size | `env.action_dim == 12` **only after `env.reset()`** — before reset `env.robots`, `env.action_dim`, `env.fixtures`, `env.objects` are all unset |
| Layout | `[0:6]` arm `OSC_POSE` delta `[dx, dy, dz, dax, day, daz]`, `[6]` gripper (`-1` open / `+1` closed), `[7:9]` mobile base, `[10:12]` torso |
| Normalization | `default_pandaomron.json` sets `input_max 1 / output_max 0.05`, so commands are in `[-1, 1]` and `1.0` means 5 cm; metre deltas must be divided by `0.05` |
| Command frame | `OSC_POSE` is `input_ref_frame: base`, and the base orientation is randomized per reset (the same command can move the eef along different world axes). `_action_frame()` probes twice and applies `pinv(frame) @ world_delta`; the z axis is unaffected |
| Object registry | `env.objects == {"obj", "dist_counter", "dist_cab"}` while `env.model.mujoco_objects` holds only fixtures. Category names (`tongs`) are never registry keys, and every entity has `body_id == None`, so poses come from `entity.root_body` |
| Object truth | `obs["obj_pos"]` is the world pose (`obs["obj"]` does not exist); `obs["obj_to_robot0_eef_pos"]` is expressed in the eef frame and must not be used as a world direction |
| Task cabinet | `env.cab` is the place target; `_check_success()` is `OU.obj_inside_of(self, "obj", self.cab) and OU.gripper_obj_far(self)`, the latter requiring the gripper to end 0.25 m away from the object |
| Cabinet geometry | `env.cab.get_int_sites(relative=False)` returns the interior box as `(p0, px, py, pz)`; hinge doors start **already open** (joint `qpos` at its limit) |
| Base motion | `base_pos` and `robot0_base` are stale `[10, 10, 0]` placeholders, the robot has **no free joint**, and torso qpos is already at its lower limit — only the velocity dims `[7:9]` can move the base |
| Gripper state | fully open `±0.036`, empty closed `≈ 0`, **holding the tongs `≈ ±0.03`** — this is the cheapest grasp check, independent of the object pose |
| Held object hang | the grasped object rides **0.08–0.22 m below the eef**, depending on which grasp plan won; any push height must be measured at runtime, never hardcoded |
| Wrist rotation rates | `daz` (`action[5]`) yaws at ~3.5°/step, `dax` (`action[3]`) at ~9.7°/step, `day` (`action[4]`) pitches at ~2.5°/step (per unit command, measured on 10-step pulses) — a quarter turn is ~9 steps on `dax` |
| Object size semantics | `obj.size` is the **full** extent (halve it); `get_bbox_points()` already returns half extents. The task object changes per episode (`7.4 × 7.3 × 20.8 cm` vs `6.2 × 4.7 × 6.5 cm`), both a touch wider than the 7.2 cm gripper span |
| Grasp hover | the descent point must lie inside the object body: `min(0.05, half_z − 0.01)`. A fixed 5 cm hover closes the fingers in mid-air above any object shorter than 12 cm |
| Vertical reach | the arm tops out around `1.53 m` in the counter-standing pose but reaches `1.69 m` once the base has rotated toward the cabinet — keep commanded heights below `1.69 m` |
| Contact blocking | counters carry fixtures (toaster ovens, microwaves) taller than the object, so a straight diagonal approach stalls mid-air; travel at a clearance height first, then descend vertically |

## Project Status

### ✅ Completed (merged in `feat-system2-lora-finetune` branch)

- ✅ RoboCasa frame export script: `scripts/data/export_frames.py`
- ✅ Offline subtask annotation pipeline: `scripts/data/gen_subtasks.py`
- ✅ Train/val split & jsonl validation utilities under `scripts/data/`
- ✅ Sliding-window RoboCasa PyTorch Dataset: `vla/datasets/robocasa_dataset.py`
- ✅ Qwen2-VL backbone wrapper: `vla/vlm_backbone/qwen2vl_backbone.py` (support base model + LoRA loading)
- ✅ Structured planner output parser & schema definition: `vla/structured_planner/`
- ✅ LoRA SFT training script for System-2 subtask planner: `scripts/train/train_lora_system2.py`
- ✅ Offline rolling closed-loop replay evaluator: `old_stuff/pre_gr00t_planner/planner_offline_replay.py` (archived)
- ✅ Batch validation inference script for System-2 planner: `old_stuff/pre_gr00t_planner/val_batch_infer_system2.py` (archived)
- ✅ Unit tests for backbone inference and planner

### ✅ Simulator environment verified (on `feat-sim-system1-integration` branch)

- ✅ `robocasa_env` conda environment built, robosuite 1.5.2 + robocasa 1.0.1 installed as editable packages
- ✅ ~23 GB of kitchen assets downloaded (textures, generative textures, fixtures, objaverse, aigen objects, lightwheel objects)
- ✅ `create_env` + `env.reset()` verified working (see **Smoke test** section above)
- ✅ Camera rendering verified at 128 × 128 and 256 × 256 through `scripts/debug/check_render.py`

### ✅ System-1 GR00T N1.5 verified (on `feat-sim-system1-integration` branch)

Checkpoint: `/root/weights/gr00t_n15_atomic/.../atomic_seen/checkpoint-60000`
(7.2 GB in two shards, 550 M DiT parameters). Contract: three 256×256 views,
16-D state, 12-D action, horizon 16, 4 denoising steps, `panda_omron`.

- ✅ Adapter runs on one A100-40GB with `MUJOCO_GL=egl`; GPU memory settles at ~11.4 GB per run
- ✅ flash-attn removed and replaced by PyTorch SDPA through three in-package edits — see `docs/GR00T_SETUP_NOTES.md` §7 pitfall 14 (reinstalling gr00t discards them)
- ✅ Closed loop reaches **3/3** on `PickPlaceCounterToCabinet` and re-checks at 2/3 on a later run
- ✅ Instruction catalog captured: **18/18** atomic_seen tasks resolved to their official phrasing (`scripts/sim/robocasa_atomic_instruction_catalog.json`, schema v3, per-task `capture_status` plus observed variants)
- ✅ Capability boundary measured with `scripts/sim/sim_atomic_probe.py`: **in-list tasks 2/3–3/3, out-of-list tasks 0/3** — see `docs/GR00T_SETUP_NOTES.md` §13
- ❌ Out-of-list composite tasks do not work and cannot be made to work by rewording: `SetupFrying` 0/1 (pan never moved), `RestockPantry` 0/3 as shipped and 0/1 when hand-split per object, `PanTransfer` 0/3, `TurnOnStove` 0/3

### 🗄️ Previous System-1: heuristic execution (superseded, kept for history)

> The five hand-coded skills below were the first System-1. They were replaced by
> the frozen GR00T policy described above: the heuristic executor cannot
> generalise past the layouts it was tuned on (`PlaceObject` worked on 1/4 seeds)
> and has no language conditioning at all. `scripts/sim/system1_skill_executor.py`
> is no longer on this branch; it survives as `old_stuff/pre_gr00t_planner/v0_system1_scripted_rules.py`.

- ✅ Five atomic skills implemented in the (now archived) `system1_skill_executor.py`: `PickObject`, `PlaceObject`, `NavigateTo`, `OpenSingleDoor`, `CloseSingleDoor`
- ✅ Action channel resolved: `action_dim == 12` → arm `[0:6]`, gripper `[6]`, mobile base `[7:9]`, torso `[10:]`; `OSC_POSE` commands normalized to `output_max = 0.05 m`
- ✅ Action frame calibrated at runtime (`_action_frame`): the OSC frame is `base`-relative and the base orientation changes per reset, so a 2×2 command→world rotation is measured before every move
- ✅ `PickObject` verified on **4/4 seeds** (`rise +0.117 / +0.142 / +0.124 / +0.142 m`), gripper `qpos ≈ ±0.03` while holding
- ✅ Grasp hover is derived from the object itself: `min(0.05, half_z − 0.01)`. The task object changes per episode (bbox `7.4 × 7.3 × 20.8 cm` on one layout, `6.2 × 4.7 × 6.5 cm` on another), and a fixed 5 cm hover closes the fingers in mid-air above any object shorter than 12 cm — which is why pick used to work on exactly one layout
- ✅ `PlaceObject` verified on **1/4 seeds**: release at the interior centre, push height compensated by the measured hang, vertical lift before retreat; the object settles at `z = 1.498 m` on a `1.46 m` shelf with `obj_inside_of` and `gripper_obj_far` both true
- ⚠️ `PlaceObject` fails on the other sampled layouts: the wrist hits the door frame and the eef stops 0.12–0.32 m short of the interior centre — the layout dependence that motivated the switch

### ⏳ Work-in-Progress / Todo

- ⏳ **Instruction folding onto the 18 atoms**: System2 emits free-form clauses; they must be mapped onto one of the 18 official phrasings before reaching GR00T. The catalog exists, the matcher does not
- ⏳ **Decide the long-horizon form**: with an atomic-only checkpoint, "one scene, two consecutive stages" is unreachable. Either compose atoms across scenes (with `NavigateKitchen` as the connective), or obtain a composite-trained checkpoint
- ⏳ Quantitative ablation study for hierarchical planning
- ⏳ Re-run the offline System2 evaluation after the `instr_exact` fix
- ⏳ Explain the `lora_crop` contradiction: `instr_exact` is 3.9 points higher than `lora` while `obj_match` is 8.7 points lower

## Project Structure

```
VLA-project/
├── robocasa/                     # RoboCasa source (editable install, includes 23 GB assets)
├── robosuite/                    # Robosuite master + master-diff patch (editable install)
├── docs/
│   └── GR00T_SETUP_NOTES.md      # Build/restore notes, known pitfalls, System-1 boundary (§13)
├── old_stuff/                    # Archived code, git-ignored
├── scripts/
│   ├── __init__.py
│   ├── data/
│   │   ├── export_frames.py                # Export frames & raw jsonl from RoboCasa
│   │   ├── gen_subtasks.py                 # Offline VLM subtask annotation
│   │   ├── build_index.py
│   │   ├── split_train_val.py              # Split dataset into train / val
│   │   ├── check_jsonl.py                  # Jsonl dataset validity checker
│   │   └── README.md
│   ├── debug/
│   │   └── check_render.py                 # Render sanity check, saves 3 camera PNGs
│   ├── eval/
│   │   ├── capture_robocasa_atomic_instructions.py  # Fill the atomic instruction catalog
│   │   ├── eval_system1_gr00t_n15_atomic.py         # Standalone System-1 scoring
│   │   └── eval_system2_offline.py                  # Offline System-2 scoring (instr_exact / obj_match)
│   ├── planner/
│   │   └── system2_qwen2vl_planner.py      # System-2 Qwen2-VL planner runtime
│   ├── setup/
│   │   ├── download_hf_data.py
│   │   ├── extract_assets.py               # Unpack kitchen assets
│   │   ├── arrange_assets.py               # Move unpacked assets into place
│   │   ├── patch_eagle25_sdpa.py           # Replace flash-attn with SDPA
│   │   ├── install_env.sh
│   │   └── README.md
│   ├── sim/
│   │   ├── system1_gr00t_n15_atomic.py          # GR00T N1.5 System-1 adapter (obs/action contract)
│   │   ├── system1_gr00t_n15_atomic_checks.py   # Contract assertions for the adapter
│   │   ├── sim_closed_loop.py                   # System2 -> instruction fold -> GR00T -> env.step
│   │   ├── sim_atomic_probe.py                  # Score any RoboCasa env over N seeds (capability probe)
│   │   ├── sim_restock_two_stage.py             # Per-object clause split + stage detector
│   │   ├── dump_env_view.py                     # Scene inspection: inventory, geometry, camera PNGs
│   │   ├── probe_restock_geometry.py            # Reach measurement for a scene
│   │   └── robocasa_atomic_instruction_catalog.json  # The 18 atomic_seen official instructions
│   └── train/
│       └── train_lora_system2.py           # LoRA SFT training script for System2 subtask planner
├── tests/
│   ├── __init__.py
│   ├── test_qwen2vl_backbone.py             # Unit test for Qwen2-VL backbone
│   ├── test_qwen2vl_video.py
│   ├── test_robocasa_sliding_window_infer.py # Sliding window planning inference test
│   └── test_system2_lora_planner.py         # Unit test for System2 LoRA planner
├── vla/
│   ├── datasets/
│   │   ├── __init__.py
│   │   └── robocasa_dataset.py              # Sliding-window torch Dataset for SFT
│   ├── structured_planner/
│   │   ├── __init__.py
│   │   ├── model_output_json_parser.py      # Parse planner structured JSON output
│   │   └── schema.py                        # Schema definition for planner output
│   ├── vlm_backbone/
│   │   ├── __init__.py
│   │   └── qwen2vl_backbone.py              # Qwen2-VL model loading & inference API
│   └── __init__.py
├── .gitignore
├── LICENSE
├── README.md
└── vla_env_backup.yml                       # Conda environment backup
```

> `robocasa/` and `robosuite/` are editable installs and are not tracked here; the
> repo expects them beside the project root on the GPU box.

## Dataset Construction Workflow

### 1. Export raw episodes from RoboCasa simulator

Run frame export script to dump sampled frames and raw index jsonl.

```bash
export PYTHONPATH=$PWD
python scripts/data/export_frames.py
```

Raw jsonl fields:

| Field | Description |
| --- | --- |
| episode_id | Unique identifier for a robot episode |
| image_paths | Ordered list of frame absolute paths |
| language_instruction | High-level natural language task instruction |
| anno_path | Path to original simulation annotation json |

### 2. Offline VLM subtask annotation

> ⚠️ Apple Silicon (Mac M series) note:
> MPS backend will cause segmentation fault on multi-frame Qwen2-VL inference. Please use **CPU** for annotation.

```bash
export PYTHONPATH=$PWD
# Small test (3 episodes)
python scripts/data/gen_subtasks.py \
  --jsonl_path exported_frames/train.jsonl \
  --out_jsonl exported_frames/tmp_test.jsonl \
  --limit 3 \
  --device cpu
# Full dataset annotation
python scripts/data/gen_subtasks.py \
  --jsonl_path exported_frames/train.jsonl \
  --out_jsonl exported_frames/train_episode_with_subtask_list.jsonl \
  --limit -1 \
  --device cpu
```

The annotated output jsonl adds one new key:

| New Field | Description |
| --- | --- |
| subtask_list | VLM-generated ordered subtask sequence, `List[str]` |

### 3. Split train / val dataset

```bash
python scripts/data/split_train_val.py
```

### 4. Dataset quality check

```bash
# Count total lines
wc -l exported_frames/train*.jsonl
# Random sample episodes for manual inspection
shuf -n 10 exported_frames/train_episode_with_subtask_list.jsonl
```

Use `scripts/data/check_jsonl.py` for automated format validation.

## Quick Start

### 1. Test Qwen2-VL backbone

```bash
export PYTHONPATH=$PWD
python tests/test_qwen2vl_backbone.py
```

### 2. Train System2 LoRA subtask planner

```bash
export PYTHONPATH=$PWD
python scripts/train/train_lora_system2.py
```

### 3. Offline rolling closed-loop replay for System-2 planner (archived)

> The replay evaluator now lives in `old_stuff/`. It scored completions with an
> embedding-cosine judge, which the real-simulator loop replaced with
> `env._check_success()`. The command below is kept as a record; check the
> archived file's `argparse` before reusing it.

```bash
export PYTHONPATH=.
python old_stuff/pre_gr00t_planner/planner_offline_replay.py \
  --dataset-jsonl ./exported_frames/dataset_subtask_val.jsonl \
  --model-name "Qwen/Qwen2-VL-2B-Instruct" \
  --lora-path ./weights/system2_subtask_lora \
  --device cpu \
  --output-dir ./outputs/exp_rolling \
  --limit-samples 1 \
  --sim-threshold 0.7
```

### 4. Offline scoring for the System-2 planner

Scores the base model and the LoRA adapter(s) side by side on a validation split.

```bash
export PYTHONPATH=$PWD
python scripts/eval/eval_system2_offline.py \
  --data ./exported_frames/dataset_subtask_val.jsonl \
  --arms base,lora,lora_crop \
  --limit 50 \
  --output outputs/eval_system2.json
```

### 5. Verify the RoboCasa simulator

```bash
conda activate robocasa_env
python scripts/debug/check_render.py       # writes 3 camera PNGs into cwd
```

For the minimal `create_env` + `env.reset()` check, run the snippet in **Smoke test: environment reset** above.

### 6. Run the real-simulator closed loop

```bash
conda activate robocasa_env
MUJOCO_GL=egl python -u scripts/sim/sim_closed_loop.py --seeds 0,1,2
```

System2 reads one frame and plans, its phases are folded into a single official
robocasa instruction, and the frozen GR00T policy executes it. The episode
verdict comes from `env._check_success()`. `--seeds` takes a comma list; the
trace goes to `--output-trace` (default `./outputs/sim_trace_v1.jsonl`).

### 7. Load dataset (used for SFT)
`vla/datasets/robocasa_dataset.py` implements a PyTorch Dataset with sliding window sampling for long video episodes.
It supports two modes:

- Sliding window mode: split long episode into fixed-length frame windows
- Full episode mode: load the whole episode without slicing

## Experiment & Evaluation Plan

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

## Future Work Roadmap

1. ✅ System-1 glue adapter: System-2 natural-language subtask → one folded official robocasa instruction (`scripts/sim/sim_closed_loop.py`)
2. ✅ Real-simulator runtime: `env._check_success()` replaces the offline embedding completion judge
3. ✅ Frozen GR00T N1.5 executing inside RoboCasa (`atomic_seen/checkpoint-60000`)
4. Map System-2's free-form clauses onto the 18 official instructions — the matcher, not the catalog, is the missing piece
5. Pick the long-horizon form: compose atoms across scenes with `NavigateKitchen` as the connective, or obtain a composite-trained checkpoint
6. Iterate System-2 LoRA fine-tuning based on closed-loop bad-case traces
7. Run ablation experiments and collect quantitative simulation results
8. Clean code, organize experiment logs and write project report

## Known Pitfalls (RoboCasa setup)

| Symptom | Root cause | Fix |
| --- | --- | --- |
| `robot_name is None` / `No private macro file found` | robosuite installed into system Python 3.14, not conda env; loaded as namespace package with `__file__ == None` | `python -m pip install -e ./robosuite --no-deps --config-settings editable_mode=compat` |
| `robosuite.__file__` is `None` even after reinstall | PEP 660 meta-path finder loses against the `robosuite/` directory in cwd | Use `--config-settings editable_mode=compat` |
| `Environment name PnPCounterToCab not found` | renaming in robocasa 1.0.x | use `PickPlaceCounterToCabinet` |
| `Kitchen.__init__() got unexpected keyword argument 'render'` | `create_env` has no `render` arg | use `render_onscreen`, or omit it |
| `Namespace robocasa not found` when using `gym.make` | robocasa registers into its own registry | call `create_env` from `robocasa.utils.env_utils` instead of `gym.make` |
| `ModuleNotFoundError: robosuite` in another env | robosuite only exists in `robocasa_env` | `conda activate robocasa_env` first |
| `No such file: setup_macros.py` | looks for single-level `robosuite/scripts/`, real path is `robosuite/robosuite/scripts/` | run `python robosuite/robosuite/scripts/setup_macros.py` |
| camera images come out `128 × 128`, too small for a VLM | robosuite default camera resolution | pass `camera_widths` / `camera_heights` to `create_env` |
| `ValueError` on `gym.make`: split not allowed | `gym.make` defaults to `split="test"` | pass `split="target"` explicitly |
| `MUJOCO_GL` crash, or black frames | EGL availability differs between rented instances; one box works, another does not | try `MUJOCO_GL=egl` first; where EGL is absent use `xvfb-run` (not installed everywhere) |

Inspect the actual registered environment names with:

```bash
python -c "
import robocasa
from robocasa.environments import ALL_KITCHEN_ENVIRONMENTS
print(len(list(ALL_KITCHEN_ENVIRONMENTS)))
"
```

## Known Limitations (System 1)

The binding constraint is the training distribution, not the code.

- **Only 18 tasks exist.** `atomic_seen` names the training set, and it is exactly the 18 tasks in `scripts/sim/robocasa_atomic_instruction_catalog.json`. Measured on 2026-12-03: in-list tasks score 2/3–3/3, out-of-list tasks score 0/3. There is no middle ground and no wording that bridges it.
- **Composite scenes fail.** `SetupFrying` ran 1200 steps without moving the pan (`pan_burner_dist` fixed at 1.3156); `RestockPantry` scored 0/3 as shipped and 0/1 when hand-split into one clause per object (single seed, so weaker evidence); `PanTransfer` 0/3.
- **Splitting a sentence does not create a skill.** `RestockPantry` was fed the plural instruction, then a single-clause version switched at the moment the first can landed. Both scored 0, because the scene is out of distribution. Reach was ruled out by measurement — one can sat 0.30 m from the end effector against a 0.85 m arm.
- **No fine-grained knob work.** `TurnOnStove` is not in the 18 (only `TurnOffStove` is) and scores 0/3. Gripper-scale manipulation of small handles should not be assumed.
- **Object shape decides grasp reliability within a task.** On `PickPlaceCounterToStove`, a mango succeeded while a cheese slice and a kebab skewer failed at the same instruction; on `PickPlaceStoveToCounter` an onion and garlic succeeded while a chicken drumstick failed. Round, blocky objects are reliable; flat or slender ones are not.
- **Instruction text matters less than the image.** In the closed loop, a wrong object name (`apple` for `egg`) still succeeded. Do not read closed-loop success as evidence of instruction understanding.
- **`split="target"` must be passed explicitly**, otherwise `gym.make` defaults to `"test"` and robocasa raises `ValueError`.

## Notes

- All exported frames and generated jsonl dataset are stored under `exported_frames/`, ignored in `.gitignore`
- Model weights, LoRA adapters and experiment outputs under `outputs/` are excluded by gitignore; do NOT commit large weights
- `robocasa/models/assets/` now contains ~23 GB of downloaded assets and must be excluded from git
- `__pycache__` folders are ignored automatically
- In `robocasa_env`, always use `python -m pip` instead of bare `pip`
- Simulator verification lives in `scripts/debug/check_render.py`; the minimal env-reset check is kept as an inline snippet in this README
- Running `scripts/debug/check_render.py` writes the three camera PNGs into the current working directory — `outputs/render_check/` is the intended place, and it is gitignored
- This project is still work-in-progress, code and workflow keep updating
- `planner_offline_replay.py` (archived) is purely an **offline replay evaluation tool**, not the runtime for real simulator.

## References

[1] RoboCasa
[2] RoboSuite
[3] Qwen2-VL
[4] Embodied Vision-Language-Action / hierarchical planning for long-horizon manipulation