# CLAUDE.md

Hierarchical embodied agent: System 2 (Qwen2-VL-2B + LoRA planner) -> folded official instruction -> System 1 (frozen GR00T N1.5 `atomic_seen/checkpoint-60000`) in RoboCasa. The simulator's `_check_success()` decides success, never a model. Read `README.md`, `docs/README.md` and `docs/research_plan.md` first.

## Where code goes
- Logic lives in `vla/` (`system1/`, `system2/`, `sim/`, `data/`, `paths.py`). `scripts/<area>/` are thin CLIs: parse arguments, call `vla`, print. `experiments/` is for one-off studies; nothing else imports from it. Full rules: `docs/project_structure.md`.
- One definition per piece of logic. Before writing a loop, env setup, success check, path or jsonl helper, look in `vla/` and call the existing one. Never copy a block between scripts.
- Weight and config paths come only from `vla/paths.py` (`VLA_WEIGHTS`, `GR00T_CKPT` override them). Never hardcode a machine path.

## Naming
- Scripts start with a verb: `run_`, `probe_`, `eval_`, `inspect_`, `check_`, `capture_`, `train_`; include the system (`eval_system1_...`). Data steps keep their run-order prefix `01_`..`05_`.
- Docs are lowercase with underscores; every new doc is added to `docs/README.md`.
- Use `git mv` for renames so history is kept.

## Commands (repo root)
```bash
python -m pip install -e . --no-deps      # makes `import vla` work; never let pip resolve dependencies
ruff check vla scripts experiments tests
python -m pytest                          # CPU only, GPU libs are stubbed in tests/conftest.py
```
GPU checks (Colab / GPU box, `MUJOCO_GL=egl`): `scripts/sim/probe_atomic_task.py --env robocasa/OpenCabinet --seeds 0,1,2` (about 2/3) and `scripts/sim/run_hierarchical_closed_loop.py --seeds 0,1,2` (2/3 to 3/3; the policy samples, so single runs vary).

## Do not break
- The System-2 prompt in `vla/system2/prompts.py` must stay byte-identical for training and inference; it contains two U+2011 non-breaking hyphens. A test pins it.
- The simulator / GR00T stack uses exact pinned versions and in-package patches (see `docs/environment_reproduction.md`, `docs/gr00t_setup_notes.md`). Do not upgrade or reinstall packages in that env.
- RoboCasa envs need `split="target"` passed explicitly.
- The default System 1 checkpoint only knows 18 atomic tasks (`configs/atomic_instruction_catalog.json`); anything else scores 0 whatever the wording (`docs/system1_limitations.md`). Other checkpoints come only from the registry in `vla/paths.py`; treat unverified ones as unverified.
- Budgets are the official ones: the task's horizon (`vla/sim/horizons.py`) and the whole 16-action chunk. Never hardcode a step budget; a different `--replan-steps` is an ablation and must be labelled as one.
- Experiments go through `scripts/eval/run_eval_grid.py` with a config in `configs/experiments/`, one result file per episode. The plan they serve is `docs/research_plan.md`.
- Tests, ruff and a golden comparison cannot prove GPU or simulator behaviour. Say so, and have the change run on a GPU before merging.

## Git
- Work on a feature branch and merge into `main` (the GPU-integration branch `feat-sim-system1-integration` was merged and deleted on 2026-12-11). `pre-refactor` tags the state before the 2026-12 restructure.
- Never commit weights, `exported_frames/`, `outputs/`, `robocasa/` or `robosuite/`.
- Historical logs from 2026-12-03 are only on the author's Mac (`~/VLA_backup/old_stuff_20261208`), see `docs/project_status.md`.
