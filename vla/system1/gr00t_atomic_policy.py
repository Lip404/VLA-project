"""
Frozen GR00T N1.5 policy wrapped as the System-1 executor for the RoboCasa
closed loop.

The wrapped checkpoint is the verified RoboCasa365 post-training policy
`atomic_seen/checkpoint-60000`, embodiment `new_embodiment`, data config
`panda_omron`. The policy is loaded once and kept frozen: this module only
calls inference, it never trains or fine-tunes anything.

Driving an env with it is `vla.sim.rollout.run_rollout`'s job; this class only
turns one observation plus one instruction into one action chunk.

Public interface
----------------
    policy = Gr00tN15AtomicSystem1(model_path=CKPT)

    # One observation + instruction -> action chunk (H, 12).
    action_chunk = policy.act(obs, instruction)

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

Instruction injection
---------------------
The System2 subtask sentence is injected here, overriding whatever annotation
text the wrapper produced, under `annotation.human.task_description`. Whether
the frozen policy still moves correctly on free-form System2 sentences is the
core open hypothesis of the pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

from vla.sim.observations import LANGUAGE_KEY

# Video / state / action keys for the `panda_omron` data config. Kept in the
# same order as the fork's PandaOmronDataConfig so the flat action vector lines
# up with `convert_action`'s slicing.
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


class Gr00tN15AtomicSystem1:
    """Inference-only System-1 wrapper around a frozen GR00T N1.5 checkpoint."""

    def __init__(
        self,
        model_path: str,
        data_config_name: str = "panda_omron",
        embodiment_tag: str = "new_embodiment",
        denoising_steps: int = 4,
        device: Optional[str] = None,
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
        """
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

    @classmethod
    def from_registry(
        cls, name: str = "atomic_seen", denoising_steps: int = 4,
        device: Optional[str] = None,
    ) -> "Gr00tN15AtomicSystem1":
        """Load a checkpoint listed in `vla.paths.GR00T_CHECKPOINTS` by name.

        The registry supplies the directory, embodiment tag and data config.
        Unverified entries print a warning: their contract is the expected one,
        not yet checked against the checkpoint's own metadata.
        """
        from vla.paths import gr00t_checkpoint, gr00t_ckpt

        entry = gr00t_checkpoint(name)
        if not entry.verified:
            print(f"[system1] warning: checkpoint {name!r} is unverified; confirm "
                  f"embodiment={entry.embodiment_tag} data_config={entry.data_config} "
                  "against its experiment_cfg/metadata.json")
        return cls(
            model_path=gr00t_ckpt(name),
            data_config_name=entry.data_config,
            embodiment_tag=entry.embodiment_tag,
            denoising_steps=denoising_steps,
            device=device,
        )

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
            instruction: sentence fed as the task language.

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
