# Project structure and conventions

## Where things go

| Directory | Holds | Rule |
| --- | --- | --- |
| `vla/` | importable library code | All logic lives here. Importing a module must not run anything. |
| `scripts/<area>/` | command-line entry points | Parse arguments, call `vla`, print. No logic that another script might want. |
| `experiments/<name>/` | one-off studies | May import `vla`; nothing in `vla/` or `scripts/` imports from here. |
| `configs/` | data files the code reads | Located through `vla/paths.py`, never through the current directory. |
| `docs/` | documentation | One topic per file. |
| `tests/` | pytest | Must pass on a CPU-only machine; GPU libraries are stubbed in `conftest.py`. |

If you are about to copy a block of code from one script into another, stop and put it in `vla/` instead. That is the single most important rule here: each piece of logic has one definition and everything else calls it.

## Where each shared piece lives

| Concern | Single definition |
| --- | --- |
| weight / config paths, `GR00T_CKPT`, `VLA_WEIGHTS` | `vla/paths.py` |
| training and inference prompt (must be byte-identical) | `vla/system2/prompts.py` |
| parsing the planner's JSON | `vla/system2/subtask_parsing.py` |
| subtasks -> one official instruction | `vla/system2/instruction_folding.py` |
| creating / resetting a RoboCasa env | `vla/sim/robocasa_env.py` |
| reading the instruction or image from an observation | `vla/sim/observations.py` |
| the rollout loop | `vla/sim/rollout.py` |
| "did the episode succeed" | `vla/sim/success.py` |
| the 18-task catalog and matching | `vla/sim/instruction_catalog.py` |
| reading / writing jsonl | `vla/data/jsonl_io.py` |

## Naming rules

- Library modules are nouns for what they hold: `rollout.py`, `success.py`, `prompts.py`.
- Scripts start with a verb saying what they do:
  `run_` (executes the pipeline), `probe_` (asks a question about the system), `eval_` (computes a score), `inspect_` / `check_` (looks at something), `capture_` (records data from the simulator), `train_`.
- A script's name includes the system it concerns: `eval_system1_...`, `train_system2_...`.
- Pipeline steps carry their run order as a prefix: `scripts/data/01_...` to `05_...`.
- Output files are named after the script that wrote them (`closed_loop_trace.jsonl`, `eval_system1_atomic_trace.jsonl`).

## Checks before committing

```bash
ruff check vla scripts experiments tests
python -m pytest
```
