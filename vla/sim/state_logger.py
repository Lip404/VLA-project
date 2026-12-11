"""Per-step privileged simulator state, recorded for failure analysis.

Nothing here feeds the policy or decides success. The log exists so that a
failed episode can be explained afterwards without re-running it: did the robot
ever grasp the object, which object moved, how far did the drawer open, when.
That is what the failure taxonomy (plan / execute / switch errors, wrong object,
dropped object, wrong placement) is labelled from.

Usage, as `run_rollout`'s `after_step` hook:

    logger = StateLogger(env, every=5, fixtures=("drawer",))
    result = run_rollout(env, policy, obs, sentence, max_steps=..., after_step=logger)
    logger.record(result.steps, result.obs)        # the final step is not hooked
    write_jsonl(path, logger.rows)

Reading privileged state is fine for analysis. It is not allowed as an input to
the agent in a leaderboard submission (agentic track: policy observations only).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

from vla.sim.trace_diagnostics import probe_state

AfterStepHook = Callable[[int, Dict[str, Any], Dict[str, Any]], None]


def _round(values: Iterable[float], ndigits: int = 4) -> List[float]:
    return [round(float(v), ndigits) for v in values]


def object_position(env: Any, obj_name: str) -> List[float]:
    """World position of a RoboCasa object, the way robocasa's own tasks read it."""
    u = env.unwrapped
    body_id = u.obj_body_id[u.objects[obj_name].name]
    return _round(np.asarray(u.sim.data.body_xpos[body_id])[:3])


class StateLogger:
    """Callable `after_step` hook that snapshots privileged state every `every` steps."""

    def __init__(
        self,
        env: Any,
        every: int = 5,
        objects: Optional[Sequence[str]] = None,
        fixtures: Sequence[str] = (),
    ) -> None:
        """
        Args:
            env: the wrapped RoboCasa env being rolled out.
            every: snapshot period in env steps (1 = every step).
            objects: object names to track; None tracks every object in the scene.
            fixtures: names of fixture attributes on the env (e.g. "drawer",
                "cab") whose door/drawer joint state should be recorded.
        """
        if every < 1:
            raise ValueError("every must be >= 1")
        self.env = env
        self.every = every
        self.objects = list(objects) if objects is not None else None
        self.fixtures = list(fixtures)
        self.rows: List[Dict[str, Any]] = []

    def __call__(self, step: int, obs: Dict[str, Any], _info: Dict[str, Any]) -> None:
        if step % self.every == 0:
            self.record(step, obs)

    def _object_names(self) -> List[str]:
        if self.objects is not None:
            return self.objects
        try:
            return sorted(self.env.unwrapped.objects)
        except Exception:  # noqa: BLE001
            return []

    def record(self, step: int, obs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Take one snapshot now and append it. Never raises: errors are logged."""
        from robocasa.utils import object_utils as OU

        u = self.env.unwrapped
        row: Dict[str, Any] = {"step": int(step)}
        if obs is not None:
            row["robot"] = probe_state(obs)

        objects: Dict[str, Any] = {}
        for name in self._object_names():
            entry: Dict[str, Any] = {}
            for key, read in (
                ("pos", lambda n=name: object_position(self.env, n)),
                ("grasped", lambda n=name: bool(OU.check_obj_grasped(u, n))),
                ("gripper_far", lambda n=name: bool(OU.gripper_obj_far(u, n))),
            ):
                try:
                    entry[key] = read()
                except Exception as exc:  # noqa: BLE001
                    entry[key + "_error"] = type(exc).__name__
            objects[name] = entry
        row["objects"] = objects

        fixtures: Dict[str, Any] = {}
        for attr in self.fixtures:
            try:
                state = getattr(u, attr).get_door_state(env=u)
                fixtures[attr] = {k: round(float(v), 4) for k, v in state.items()}
            except Exception as exc:  # noqa: BLE001
                fixtures[attr] = {"error": type(exc).__name__}
        if fixtures:
            row["fixtures"] = fixtures

        self.rows.append(row)
        return row


def chain_hooks(*hooks: Optional[AfterStepHook]) -> Optional[AfterStepHook]:
    """Combine several `after_step` hooks into one; None entries are skipped."""
    active = [h for h in hooks if h is not None]
    if not active:
        return None

    def run_all(step: int, obs: Dict[str, Any], info: Dict[str, Any]) -> None:
        for hook in active:
            hook(step, obs, info)

    return run_all
