"""Official evaluation budgets: how many steps an episode gets and how many
actions of each predicted chunk are executed.

Both numbers come from the official GR00T evaluation client for RoboCasa365
(`robocasa-benchmark/Isaac-GR00T`, `scripts/run_eval.py`):

    horizon = get_task_horizon(env_name)      # per task, robocasa >= 1.0.1
    n_action_steps = 16                        # the whole predicted chunk

Earlier scripts in this repo used a flat 750-step budget and consumed 5 actions
per chunk. 750 is below the official budget of every composite task
(1200 to 4350 steps) and of several atomic ones (OpenCabinet 1050, CloseFridge
900), so success rates measured that way are not comparable with the paper or
the leaderboard. Five-action replanning is kept available as an ablation, not as
the default.
"""

from __future__ import annotations

from typing import Optional

# Actions executed from each predicted GR00T chunk, as in the official client.
OFFICIAL_ACTION_STEPS = 16


def bare_task_name(env_name: str) -> str:
    """`robocasa/OpenDrawer` -> `OpenDrawer`."""
    return env_name.split("/", 1)[1] if "/" in env_name else env_name


def task_horizon(env_name: str) -> int:
    """Official step budget of one task, read from robocasa's dataset registry.

    Raises ValueError for a name robocasa does not register, instead of falling
    back to a guess: a wrong budget silently changes every success rate.
    """
    from robocasa.utils.dataset_registry_utils import get_task_horizon

    name = bare_task_name(env_name)
    try:
        return int(get_task_horizon(name))
    except ValueError:
        raise ValueError(f"robocasa has no registered horizon for task {name!r}") from None


def resolve_max_steps(env_name: str, max_steps: Optional[int]) -> int:
    """An explicit `--max-steps` wins; otherwise the task's official horizon."""
    if max_steps is not None:
        return int(max_steps)
    return task_horizon(env_name)
