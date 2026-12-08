# Troubleshooting RoboCasa setup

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
