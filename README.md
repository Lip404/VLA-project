# VLA-project

A hierarchical embodied agent for language-driven robot manipulation in RoboCasa.

- **System 2 (planner)**: Qwen2-VL-2B-Instruct + LoRA. Looks at the scene and a task instruction and writes an ordered JSON list of subtasks.
- **System 1 (executor)**: the frozen GR00T N1.5 `atomic_seen/checkpoint-60000` policy. Takes one instruction, three 256x256 camera views and the robot state, and predicts a chunk of 16 twelve-dimensional actions.
- **Verdict**: always the simulator (`env._check_success()`), never a model.

System 2's free-form subtasks are folded into one of the official RoboCasa phrasings (`vla/system2/instruction_folding.py`) before System 1 sees them, because the default System 1 checkpoint knows exactly 18 atomic tasks and scores 0 on anything else. See `docs/system1_limitations.md`; other RoboCasa365 checkpoints are listed in `vla/paths.py`.

Episodes run with the official budgets: each task's own horizon and the whole 16-action chunk (`vla/sim/horizons.py`).

## Layout

```
vla/          importable library (the logic lives here)
  paths.py        where weights and configs are; the only place that knows
  system1/        frozen GR00T policy wrapper (inference only)
  system2/        planner, prompt, JSON parsing, instruction folding, offline scoring
  sim/            env creation, observations, the rollout loop, success check, official
                  budgets, instruction templates, oracle sub-task chains, state logging
  eval/           resumable experiment grids and their statistics
  data/           jsonl helpers
scripts/      thin command-line entry points
  data/           01..05  dataset pipeline, in run order
  train/          System-2 LoRA training
  eval/           experiment grids and summaries, System-1 / System-2 scoring
  sim/            closed loop, capability probe, chain checks, scene inspection, render check
  setup/          Colab install and restore
experiments/  one-off studies, not part of the pipeline
configs/      data the code reads (18-task catalog, 65-task templates, experiment configs)
docs/         everything else to read
tests/        pytest, runs on CPU with no GPU or simulator
```

Details and naming rules: `docs/project_structure.md`.

## Setup

```bash
python -m pip install -e . --no-deps      # makes `import vla` work from anywhere
```

`--no-deps` is on purpose: the simulator / GR00T stack needs exact pinned versions that `scripts/setup/` installs. On Colab, `scripts/setup/restore_colab.sh` does everything including this step (see `scripts/setup/README.md`). Other environments: `docs/local_environment_setup.md`, `docs/environment_reproduction.md`.

Check where the code expects weights: `python -m vla.paths`.

## Common commands

All from the repository root.

```bash
# unit tests (CPU only)
python -m pytest

# render check
MUJOCO_GL=egl python scripts/sim/check_render.py --output-dir outputs/render_check

# can the frozen policy do task X?  (OpenCabinet is expected to score about 2/3)
MUJOCO_GL=egl python -u scripts/sim/probe_atomic_task.py --env robocasa/OpenCabinet --seeds 0,1,2

# full hierarchical loop: plan -> fold -> execute -> simulator verdict
MUJOCO_GL=egl python -u scripts/sim/run_hierarchical_closed_loop.py --seeds 0,1,2

# experiment grid from a config (resumable; one json per episode), then its summary
MUJOCO_GL=egl python -u scripts/eval/run_eval_grid.py --config configs/experiments/p0_baseline.json
python scripts/eval/summarize_eval_grid.py outputs/grids/p0_baseline

# check the oracle sub-task chains in the simulator, no policy
MUJOCO_GL=egl python -u scripts/sim/check_task_chains.py --seeds 0,1,2 --check-side

# System-1 success rate on one task
MUJOCO_GL=egl python scripts/eval/eval_system1_atomic_success.py --env-name PickPlaceCounterToCabinet --n-episodes 5

# System-2 offline scoring
python scripts/eval/eval_system2_planner_offline.py --data exported_frames/dataset_subtask_val.jsonl --arms base,lora --limit 50

# train the planner
python scripts/train/train_system2_planner_lora.py
```

Every script accepts `--help`. The dataset pipeline is in `docs/data_pipeline.md`.

## Documentation

| File | Content |
| --- | --- |
| `docs/project_structure.md` | what each directory is for, naming rules, where new code goes |
| `docs/rename_map.md` | old file name -> new file name, and every behaviour change in the refactor |
| `docs/research_plan.md` | research questions, experiment phases, conditions, decision rules |
| `docs/project_status.md` | what works, what does not, what is next |
| `docs/system1_limitations.md` | the 18-task boundary and the measurements behind it |
| `docs/robocasa_control_facts.md` | observation schema and control facts measured on PandaOmron |
| `docs/troubleshooting.md` | setup errors and fixes |
| `docs/data_pipeline.md` | the five data scripts |
| `docs/README.md` | index of all documents |
| `docs/gr00t_setup_notes.md`, `docs/environment_reproduction.md` | how the GR00T / simulator environment was built and verified |

## Notes

- `exported_frames/`, `outputs/`, `weights/`, `robocasa/` and `robosuite/` are git-ignored; never commit weights or the 23 GB asset tree.
- In the simulator env use `python -m pip`, never bare `pip`.
- Work in progress; the code and workflow keep changing.

## References

[1] RoboCasa  [2] RoboSuite  [3] Qwen2-VL  [4] GR00T N1.5
