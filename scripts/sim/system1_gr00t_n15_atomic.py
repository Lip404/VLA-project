"""
system1_gr00t_n15_atomic.py

Frozen GR00T N1.5 policy wrapped as the System-1 executor for the RoboCasa
closed loop. This replaces the v0 hand-written heuristic executor
(`v0_system1_scripted_rules.py`); the v0 file is kept frozen as a baseline.

The wrapped checkpoint is the verified RoboCasa365 post-training policy
`atomic_seen/checkpoint-60000`, embodiment `new_embodiment`, data config
`panda_omron`. The policy is loaded once and kept frozen: this module only
calls inference, it never trains or fine-tunes anything.

Public interface
----------------
    policy = Gr00tN15AtomicSystem1(model_path=CKPT)

    # Pure inference: one observation + instruction -> action chunk (H, 12).
    action_chunk = policy.act(obs, instruction)

    # Drive the env for one subtask, mirroring the old `system1_execute` call.
    done, rgb = policy.execute(env, obs, instruction, max_steps=300)

Observation contract
--------------------
The env is created through the robocasa gym wrapper (`gym.make("robocasa/...")`),
which already emits GR00T-format keys:

    video.robot0_agentview_left   (H, W, 3) uint8
    video.robot0_agentview_right  (H, W, 3) uint8
    video.robot0_eye_in_hand       (H, W, 3) uint8
    state.end_effector_position_relative       (3,) float
    state.end_effector_rotation_relative       (4,) quat float
    state.gripper_qpos                         (2,) float
    state.base_position                        (3,) float
    state.base_rotation                         (4,) quat float
    annotation.human.task_description          str

The adapter reads these keys directly. It does NOT re-implement the wrapper's
obs conversion; if a key is missing, that is an env-setup problem to fix on the
card, not something to paper over here.

Action contract (flat 12-dim, matches
`robocasa.utils.env_utils.convert_action`)
------------------------------------------
    [0:3]   action.end_effector_position
    [3:6]   action.end_effector_rotation (axis-angle)
    [6:7]   action.gripper_close
    [7:11]  action.base_motion (4)
    [11:12] action.control_mode (1)

`execute()` converts each flat action vector back to the dict the wrapped env
expects, using the same `convert_action` helper the official eval client uses.

Instruction injection
---------------------
The System2 subtask sentence is injected here, overriding whatever annotation
text the wrapper produced, under `annotation.human.task_description`. Whether
the frozen policy still moves correctly on free-form System2 sentences is the
core open hypothesis of the pipeline; test it before wiring the full loop.
"""

from __future__ import annotations

import collections
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np

# Video / state / action / language keys for the `panda_omron` data config.
# Kept in the same order as the fork's PandaOmronDataConfig so the flat action
# vector lines up with `convert_action`'s slicing.
VIDEO_KEYS = (
    "video.robot0_agentview_left",
    "video.robot0_agentview_right",
    "video.robot0_eye_in_hand",
)

STATE_KEYS = (
    "state.end_effector_position_relative",
    "state.end_effector_rotation_relative",
    "state.gripper_qpos",
    "state.base_position",
    "state.base_rotation",
)

ACTION_KEYS = (
    "action.end_effector_position",
    "action.end_effector_rotation",
    "action.gripper_close",
    "action.base_motion",
    "action.control_mode",
)

LANGUAGE_KEY = "annotation.human.task_description"

# Raw robocasa camera key kept as a fallback when the env was created through
# `create_env` instead of the gym wrapper.
_RAW_RIGHT_CAMERA = "robot0_agentview_right_image"


class Gr00tN15AtomicSystem1:
    """Inference-only System-1 wrapper around a frozen GR00T N1.5 checkpoint."""

    def __init__(
        self,
        model_path: str,
        data_config_name: str = "panda_omron",
        embodiment_tag: str = "new_embodiment",
        denoising_steps: int = 4,
        device: Optional[str] = None,
        replan_steps: int = 5,
    ) -> None:
        """Load the policy once. Heavy gr00t imports stay inside this method so
        this module can be imported on a machine without gr00t installed.

        Args:
            model_path: local checkpoint dir containing config.json,
                model-*.safetensors and experiment_cfg/metadata.json.
            data_config_name: key into `DATA_CONFIG_MAP`; verified value
                `panda_omron`.
            embodiment_tag: checkpoint embodiment tag; verified
                `new_embodiment`.
            denoising_steps: action-head denoising steps; verified 4.
            device: torch device. None lets Gr00tPolicy choose (cuda if
                available, else cpu).
            replan_steps: number of actions consumed from each predicted chunk
                before asking the policy for a new one.
        """
        # Lazy imports: the Mac-side working copy does not have gr00t installed.
        from gr00t.experiment.data_config import DATA_CONFIG_MAP
        from gr00t.model.policy import Gr00tPolicy

        data_config = DATA_CONFIG_MAP[data_config_name]
        policy_kwargs: Dict[str, Any] = {
            "model_path": model_path,
            "modality_config": data_config.modality_config(),
            "modality_transform": data_config.transform(),
            "embodiment_tag": embodiment_tag,
            "denoising_steps": denoising_steps,
        }
        if device is not None:
            policy_kwargs["device"] = device

        self._policy = Gr00tPolicy(**policy_kwargs)
        self.replan_steps = replan_steps

        # Exposed so the closed loop can pick up the post-execution observation
        # and info dict without querying the env a second time. `execute()`
        # refreshes both on every call.
        self.last_obs: Optional[Dict[str, Any]] = None
        self.last_info: Dict[str, Any] = {}

    # ------------------------------------------------------------------ infer

    def _build_groot_obs(self, obs: Dict[str, Any], instruction: str) -> Dict[str, Any]:
        """Translate the wrapper-format obs into GR00T's flat inference dict.

        Single-example input (horizon T=1); the policy adds and strips the
        batch dimension internally, matching the official eval client path.
        """
        if not instruction or not str(instruction).strip():
            raise ValueError("instruction must be a non-empty subtask sentence")

        groot_obs: Dict[str, Any] = {}

        for key in VIDEO_KEYS:
            if key not in obs:
                raise KeyError(f"missing camera observation: {key}")
            frame = np.asarray(obs[key], dtype=np.uint8)
            groot_obs[key] = frame[None]  # (1, H, W, 3)

        for key in STATE_KEYS:
            if key not in obs:
                raise KeyError(f"missing state observation: {key}")
            state = np.asarray(obs[key], dtype=np.float32)
            groot_obs[key] = state[None] if state.ndim == 1 else state

        # Inject the System2 subtask sentence, overriding the wrapper annotation.
        groot_obs[LANGUAGE_KEY] = [str(instruction)]
        return groot_obs

    def act(self, obs: Dict[str, Any], instruction: str) -> np.ndarray:
        """Return one predicted action chunk, shape (action_horizon, 12).

        Args:
            obs: current observation in the wrapper-format contract above.
            instruction: System2 subtask sentence fed as the task language.

        Returns:
            Flat action chunk (H, 12) in the contract layout described in the
            module docstring. Rows are physical-unit actions, already
            un-normalized by the policy.
        """
        groot_obs = self._build_groot_obs(obs, instruction)
        action_dict = self._policy.get_action(groot_obs)

        pieces = [np.asarray(action_dict[key], dtype=np.float32) for key in ACTION_KEYS]
        chunk = np.concatenate(pieces, axis=-1)

        # Strip a leading batch dim if the policy returned one.
        if chunk.ndim == 3:
            chunk = chunk[0]
        if chunk.ndim == 1:
            chunk = chunk[None]
        if chunk.ndim != 2 or chunk.shape[1] != 12:
            raise RuntimeError(
                f"unexpected action chunk shape {chunk.shape}; expected (H, 12)"
            )
        return chunk

    # ------------------------------------------------------------- env driving

    def execute(
        self,
        env: Any,
        obs: Dict[str, Any],
        instruction: str,
        max_steps: int,
        replan_steps: Optional[int] = None,
    ) -> Tuple[bool, Optional[np.ndarray]]:
        """Run one subtask in the env, mirroring the old `system1_execute` call.

        The policy predicts a chunk of 16 actions; we consume `replan_steps`
        of them before re-planning, exactly like the official eval client.

        Args:
            env: wrapped RoboCasa gym env.
            obs: current observation in the wrapper-format contract.
            instruction: System2 subtask sentence to execute.
            max_steps: hard step budget for this subtask.
            replan_steps: override `self.replan_steps` for this call.

        Returns:
            (subtask_done, latest_rgb_frame). `subtask_done` comes from the
            env success signal; the frame is the right agent-view image of the
            last step, or None if no step ran.

        Side effects:
            `self.last_obs` and `self.last_info` hold the observation and info
            dict produced by the final step, so the caller can chain the next
            subtask without re-querying the env.
        """
        from robocasa.utils.env_utils import convert_action

        # gymnasium wrappers do not forward attribute names that start with an
        # underscore, so `env._check_success` must be read off the raw env.
        env_target = getattr(env, "unwrapped", env)

        n_replan = replan_steps if replan_steps is not None else self.replan_steps
        plan: Deque[np.ndarray] = collections.deque()
        done = False
        last_rgb: Optional[np.ndarray] = None
        last_info: Dict[str, Any] = {}

        for _ in range(max_steps):
            if not plan:
                chunk = self.act(obs, instruction)
                for t in range(min(n_replan, chunk.shape[0])):
                    plan.append(chunk[t])

            action_vec = plan.popleft()
            action_dict = convert_action(action_vec)
            obs, _reward, terminated, truncated, info = env.step(action_dict)
            last_info = info

            last_rgb = self._read_rgb(obs)
            success = bool(info.get("success", False))
            if not success and hasattr(env_target, "_check_success"):
                try:
                    success = bool(env_target._check_success())
                except Exception:
                    success = False

            if success:
                done = True
                break
            if terminated or truncated:
                break

        self.last_obs = obs
        self.last_info = last_info
        return done, last_rgb

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _read_rgb(obs: Dict[str, Any]) -> Optional[np.ndarray]:
        """Latest right agent-view frame from either obs key convention."""
        wrapper_key = "video.robot0_agentview_right"
        if wrapper_key in obs:
            return np.asarray(obs[wrapper_key])
        if _RAW_RIGHT_CAMERA in obs:
            # Raw robocasa frames are rendered vertically flipped; reverse rows.
            return np.asarray(obs[_RAW_RIGHT_CAMERA])[::-1]
        return None
