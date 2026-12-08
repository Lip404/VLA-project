# experiments

One-off studies that used the pipeline but are not part of it. Each subdirectory is self-contained and documents its own result in the script's docstring.

| Directory | Question | Result |
| --- | --- | --- |
| `restock_pantry/` | Does splitting a plural instruction into one clause per can let System 1 succeed on `RestockPantry`? | No: the scene is outside the 18 trained tasks (`docs/system1_limitations.md`). The scripts remain as the reference stage detector and reach measurement. |

Nothing in `vla/` or `scripts/` may import from here.
