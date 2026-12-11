# System 1 limitations

The binding constraint is the training distribution, not the code.

These limits are those of the 18-task checkpoint `atomic_seen/checkpoint-60000`.
Other RoboCasa365 checkpoints (65 atomic tasks, composite, lifelong phases) are
listed in `vla/paths.py` and are the subject of the research plan.

The measurements below were taken with a flat 750-step budget and 5-action
replanning, before the scripts switched to the official per-task horizon and
16-action chunks (`vla/sim/horizons.py`). The in-list / out-of-list contrast
is large enough to stand; the exact rates are not comparable with the paper.

- **Only 18 tasks exist.** `atomic_seen` names the training set, and it is exactly the 18 tasks in `configs/atomic_instruction_catalog.json`. Measured on 2026-12-03: in-list tasks score 2/3–3/3, out-of-list tasks score 0/3. There is no middle ground and no wording that bridges it.
- **Composite scenes fail.** `SetupFrying` ran 1200 steps without moving the pan (`pan_burner_dist` fixed at 1.3156); `RestockPantry` scored 0/3 as shipped and 0/1 when hand-split into one clause per object (single seed, so weaker evidence); `PanTransfer` 0/3.
- **Splitting a sentence does not create a skill.** `RestockPantry` was fed the plural instruction, then a single-clause version switched at the moment the first can landed. Both scored 0, because the scene is out of distribution. Reach was ruled out by measurement — one can sat 0.30 m from the end effector against a 0.85 m arm.
- **No fine-grained knob work.** `TurnOnStove` is not in the 18 (only `TurnOffStove` is) and scores 0/3. Gripper-scale manipulation of small handles should not be assumed.
- **Object shape decides grasp reliability within a task.** On `PickPlaceCounterToStove`, a mango succeeded while a cheese slice and a kebab skewer failed at the same instruction; on `PickPlaceStoveToCounter` an onion and garlic succeeded while a chicken drumstick failed. Round, blocky objects are reliable; flat or slender ones are not.
- **Instruction text matters less than the image.** In the closed loop, a wrong object name (`apple` for `egg`) still succeeded. Do not read closed-loop success as evidence of instruction understanding.
- **`split="target"` must be passed explicitly**, otherwise `gym.make` defaults to `"test"` and robocasa raises `ValueError`.
