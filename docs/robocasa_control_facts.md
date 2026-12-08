# RoboCasa simulator facts

Observation schema, how to create and smoke-test an env, and the control facts measured on `PandaOmron`.

## Creating an environment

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

## Smoke test: environment reset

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

## Observation keys (`obs` dict)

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

## Render sanity check

`scripts/sim/check_render.py` resets the environment, saves the three camera views as PNG files and prints the mean pixel value of each image, so you can tell at a glance whether rendering is black.

```bash
MUJOCO_GL=egl python scripts/sim/check_render.py --output-dir outputs/render_check
```

A mean pixel value in the tens-to-~150 range means the scene renders correctly; a value near zero means a black frame. `outputs/` is git-ignored.

**Camera resolution.** The default is `128 × 128`, which is too coarse for VLM input — the wrist view loses most of the grasp geometry. `scripts/sim/check_render.py` requests `256 × 256` via `camera_widths` / `camera_heights`:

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

## Control facts (verified on `PandaOmron`)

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
