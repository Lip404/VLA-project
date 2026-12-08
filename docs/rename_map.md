# Refactor notes: renames, removals and behaviour changes

Branch `refactor/cleanup`. History is preserved: files were moved with `git mv`, so
`git log --follow <new path>` shows the old history.

## Renamed or moved

| Old | New |
| --- | --- |
| `scripts/paths.py` | `vla/paths.py` |
| `scripts/sim/system1_gr00t_n15_atomic.py` | `vla/system1/gr00t_atomic_policy.py` |
| `scripts/planner/system2_qwen2vl_planner.py` | `vla/system2/qwen2vl_lora_planner.py` |
| `scripts/sim/system1_gr00t_n15_atomic_checks.py` | `vla/sim/trace_diagnostics.py` |
| `scripts/sim/sim_closed_loop.py` | `scripts/sim/run_hierarchical_closed_loop.py` |
| `scripts/sim/sim_atomic_probe.py` | `scripts/sim/probe_atomic_task.py` |
| `scripts/sim/dump_env_view.py` | `scripts/sim/inspect_env_scene.py` |
| `scripts/debug/check_render.py` | `scripts/sim/check_render.py` |
| `scripts/eval/capture_robocasa_atomic_instructions.py` | `scripts/sim/capture_atomic_instruction_catalog.py` |
| `scripts/eval/eval_system1_gr00t_n15_atomic.py` | `scripts/eval/eval_system1_atomic_success.py` |
| `scripts/eval/eval_system2_offline.py` | `scripts/eval/eval_system2_planner_offline.py` (its helpers moved to `vla/system2/offline_eval.py`) |
| `scripts/sim/sim_restock_two_stage.py` | `experiments/restock_pantry/run_two_stage_rollout.py` |
| `scripts/sim/probe_restock_geometry.py` | `experiments/restock_pantry/measure_reach_geometry.py` |
| `scripts/sim/robocasa_atomic_instruction_catalog.json` | `configs/atomic_instruction_catalog.json` |
| `scripts/data/export_frames.py` | `scripts/data/01_export_episode_frames.py` |
| `scripts/data/build_index.py` | `scripts/data/02_build_episode_index.py` |
| `scripts/data/gen_subtasks.py` | `scripts/data/03_annotate_episode_subtasks.py` |
| `scripts/data/split_train_val.py` | `scripts/data/04_split_train_val.py` |
| `scripts/data/check_jsonl.py` | `scripts/data/05_inspect_dataset_sample.py` |
| `scripts/data/README.md` | `docs/data_pipeline.md` (step order corrected: the real order is export, index, annotate, split, inspect) |
| `scripts/train/train_lora_system2.py` | `scripts/train/train_system2_planner_lora.py` |
| `docs/ENVIRONMENT_REPRODUCTION.md` | `docs/environment_reproduction.md` |
| `docs/GR00T_SETUP_NOTES.md` | `docs/gr00t_setup_notes.md` |

Output file names changed too: `sim_trace_v1.jsonl` is now `closed_loop_trace.jsonl`,
`eval_gr00t_atomic_trace.jsonl` is now `eval_system1_atomic_trace.jsonl`.

## Removed (unused or superseded; still in git history)

- `old_stuff/` (7 files, pre-GR00T planner and heuristic System 1)
- `vla/vlm_backbone/`, `vla/structured_planner/`, `vla/datasets/` and the four tests that only covered them
- `tests/__init__.py`, `scripts/__init__.py`
- `SubtaskVerdict` / `judge_subtask` in the diagnostics module (nothing used them)
- `Gr00tN15AtomicSystem1.execute()` and its `replan_steps` constructor argument: stepping the env is `vla.sim.rollout.run_rollout`'s job; the policy only predicts actions
- `vla_env_backup.yml` references (the file is git-ignored and was never in the repo)

## One definition instead of many copies

| Logic | Before | Now |
| --- | --- | --- |
| rollout loop | 4 copies | `vla.sim.rollout.run_rollout` |
| env creation / reset | 6 `gym.make` sites | `vla.sim.robocasa_env.make_env`, `reset_env` |
| success check | 3 copies | `vla.sim.success` |
| reading instruction / image from obs | several | `vla.sim.observations` |
| jsonl read / write | several | `vla.data.jsonl_io` |
| weight paths | scattered | `vla.paths` |
| training and inference prompt | 2 copies that had to match by hand | `vla.system2.prompts` |

## Behaviour changes (intentional)

1. `read_task_instruction`: when an observation has a key containing `task_description` but not
   `annotation`, the old code could return an unrelated `annotation.*` value (for example the task
   *name*). It now prefers any `task_description` key first. The golden comparison against the old
   code showed this was the only difference.
2. Success check: an environment whose `_check_success()` returns an array now counts as success
   if any element is true (the old rollout treated an array as failure).
3. `GR00T_CKPT` is honoured by `vla.paths.gr00t_ckpt()` everywhere.
4. The catalog path no longer depends on the current directory.
5. Scripts that had hardcoded Mac paths or constants now take arguments (`--lerobot-root`,
   `--project-root`, `--output-dir`, ...).
6. Run scripts after `python -m pip install -e . --no-deps` (or with `PYTHONPATH=.`).

## What was verified

- `ruff` clean, 86 tests pass on CPU (prompt text byte-for-byte, parsing, folding, key remap,
  rollout loop with a fake env, every module imports and every script answers `--help`).
- A golden comparison of the pure functions against the old code: identical except item 1 above.
- **Not verified**: anything that needs the GPU or the simulator (model loading, a real rollout).
  Run the commands in `README.md` on Colab before merging.
