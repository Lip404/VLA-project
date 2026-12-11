"""Drive a RoboCasa env with a policy until it succeeds, ends or runs out of steps.

This is the only place the "ask the policy for an action chunk, consume a few
actions, step the env, check success" loop is written. The closed loop, the
atomic-task probe, the System-1 evaluation and the experiments all call
`run_rollout`; they differ only in the optional hooks they pass.

The policy predicts a chunk of actions (16 for GR00T) and `replan_steps` of them
are consumed before asking again. The default consumes the whole chunk, which is
what the official eval client does (`n_action_steps=16`, see
`vla.sim.horizons`); smaller values are an ablation.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np

from vla.sim.horizons import OFFICIAL_ACTION_STEPS
from vla.sim.observations import read_agentview_rgb
from vla.sim.success import episode_success

# before_step(step, obs) -> True to discard the queued actions and re-plan.
BeforeStep = Callable[[int, Dict[str, Any]], bool]
# after_step(step, obs, info), called only after steps that did not end the rollout.
AfterStep = Callable[[int, Dict[str, Any], Dict[str, Any]], None]


@dataclass
class RolloutResult:
    success: bool
    outcome: str  # "success" | "terminated" | "max_steps"
    steps: int
    obs: Dict[str, Any]
    info: Dict[str, Any]
    frames: List[np.ndarray] = field(default_factory=list)


def _default_action_converter() -> Callable[[np.ndarray], Any]:
    # Imported lazily so this module loads without robocasa installed.
    from robocasa.utils.env_utils import convert_action

    return convert_action


def run_rollout(
    env: Any,
    policy: Any,
    obs: Dict[str, Any],
    instruction: str,
    *,
    max_steps: int,
    replan_steps: int = OFFICIAL_ACTION_STEPS,
    collect_frames: bool = False,
    before_step: Optional[BeforeStep] = None,
    after_step: Optional[AfterStep] = None,
    action_converter: Optional[Callable[[np.ndarray], Any]] = None,
    success_fn: Optional[Callable[[Any, Dict[str, Any]], bool]] = None,
) -> RolloutResult:
    """Run one episode and report how it ended.

    Args:
        env: wrapped RoboCasa gym env, already reset; `obs` is its observation.
        policy: anything with `act(obs, instruction) -> (H, action_dim)` array.
        instruction: the sentence the policy is conditioned on.
        max_steps: hard step budget. Use `vla.sim.horizons.task_horizon` for
            the official per-task value.
        replan_steps: actions consumed from each predicted chunk (official: 16).
        collect_frames: keep the right agent-view frame of every step.
        before_step: called at the top of every step; return True to clear the
            queued actions (used by stage detectors that switch instruction).
        after_step: called after every step that did not end the rollout
            (progress logging).
        action_converter: flat action vector -> dict the env expects. Defaults
            to robocasa's `convert_action`.
        success_fn: `(env, info) -> bool` replacing the env's own verdict. Used by
            multi-stage experiments, where the env's task is only the first stage.
    """
    convert = action_converter or _default_action_converter()
    plan: Deque[np.ndarray] = collections.deque()
    frames: List[np.ndarray] = []
    info: Dict[str, Any] = {}
    steps = 0
    success = False
    outcome = "max_steps"

    for step in range(1, max_steps + 1):
        if before_step is not None and before_step(step, obs):
            plan.clear()
        if not plan:
            chunk = policy.act(obs, instruction)
            plan.extend(chunk[:replan_steps])

        obs, _reward, terminated, truncated, info = env.step(convert(plan.popleft()))
        steps = step

        if collect_frames:
            frame = read_agentview_rgb(obs)
            if frame is not None:
                frames.append(frame)

        success = (success_fn or episode_success)(env, info)
        if success:
            outcome = "success"
            break
        if terminated or truncated:
            outcome = "terminated"
            break
        if after_step is not None:
            after_step(step, obs, info)

    return RolloutResult(
        success=success, outcome=outcome, steps=steps, obs=obs, info=info, frames=frames
    )
