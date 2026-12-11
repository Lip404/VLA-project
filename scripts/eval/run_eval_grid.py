"""Run an experiment grid from a json config; safe to interrupt and re-run.

Each condition names a GR00T checkpoint (from `vla.paths.GR00T_CHECKPOINTS`)
and a mode:

    whole    the env's own instruction for the whole episode (A1 / C1). If the
             task has an oracle chain, stage progress is observed, not used.
    chain    oracle sub-tasks with simulator switching (A3 / C3);
             "variant": "official" (template wording) or "edited" (composite
             destination).
    atomic   the env's own instruction on an atomic task (baselines, P1).

Any condition may set "instruction": a fixed sentence that replaces the env's
own, with "{obj:NAME}" filled by the env's name for object NAME. That is how
the language probe asks for the wrong object, e.g.
"Pick the {obj:knife} from the drawer and place it on the counter."

Budgets default to the official per-task horizon and 16-action chunks
(`vla.sim.horizons`). Results land one json per episode under
outputs/grids/<config name>/, plus a .states.jsonl privileged-state log when
"log_every" > 0. Summarise with scripts/eval/summarize_eval_grid.py.

Usage (project root, GPU box):

    export MUJOCO_GL=egl
    python -u scripts/eval/run_eval_grid.py --config configs/experiments/p0_baseline.json
    python -u scripts/eval/run_eval_grid.py --config ... --limit 20      # fit one session
    python -u scripts/eval/run_eval_grid.py --config ... --dry-run       # list, run nothing
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict

from vla.data.jsonl_io import write_jsonl
from vla.eval.runner import EpisodeSpec, ResultStore, expand_grid, run_grid
from vla.paths import REPO_ROOT
from vla.sim.horizons import OFFICIAL_ACTION_STEPS, resolve_max_steps, task_horizon
from vla.sim.observations import read_task_instruction
from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.rollout import run_rollout
from vla.sim.state_logger import StateLogger, chain_hooks
from vla.sim.success import episode_success
from vla.sim.task_chains import CHAINS, get_chain, run_chain, watch_stages

MODES = ("whole", "chain", "atomic")
_OBJ = re.compile(r"\{obj:([A-Za-z0-9_]+)\}")


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--short",
                                        "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def fill_objects(sentence: str, env: Any) -> str:
    return _OBJ.sub(lambda m: env.unwrapped.get_obj_lang(obj_name=m.group(1)), sentence)


def validate(cfg: Dict[str, Any]) -> None:
    for cond in cfg["conditions"]:
        if cond.get("mode") not in MODES:
            raise SystemExit(f"condition {cond.get('name')}: mode must be one of {MODES}")
        if cond["mode"] == "chain":
            missing = [t for t in cfg["tasks"] if t not in CHAINS]
            if missing:
                raise SystemExit(f"condition {cond['name']}: no oracle chain for {missing}")


class EpisodeRunner:
    """Loads one policy at a time and runs single episodes for `run_grid`."""

    def __init__(self, cfg: Dict[str, Any], store: ResultStore, device: str) -> None:
        self.cfg, self.store, self.device = cfg, store, device
        self.conditions = {c["name"]: c for c in cfg["conditions"]}
        self._policy, self._loaded = None, None
        self.commit = git_commit()

    def policy_for(self, checkpoint: str):
        if self._loaded != checkpoint:
            from vla.system1.gr00t_atomic_policy import Gr00tN15AtomicSystem1

            if self._policy is not None:  # free the previous model before loading the next
                import gc

                import torch

                self._policy = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            self._policy = Gr00tN15AtomicSystem1.from_registry(checkpoint, device=self.device)
            self._loaded = checkpoint
        return self._policy

    def __call__(self, spec: EpisodeSpec) -> Dict[str, Any]:
        import numpy as np
        import torch

        cond = self.conditions[spec.condition]
        checkpoint = cond.get("checkpoint", self.cfg.get("checkpoint", "atomic_seen"))
        policy = self.policy_for(checkpoint)
        replan = int(self.cfg.get("replan_steps", OFFICIAL_ACTION_STEPS))
        chain = get_chain(spec.task) if spec.task in CHAINS else None
        env_name = chain.env_name if chain is not None else spec.task

        noise_seed = spec.seed * 1000 + spec.rep
        torch.manual_seed(noise_seed)
        np.random.seed(noise_seed)
        env = make_env(env_name, self.cfg.get("split", "target"), spec.seed)
        try:
            obs = reset_env(env)
            budget = resolve_max_steps(env_name, self.cfg.get("max_steps"))
            if chain is not None and chain.budget_tasks and self.cfg.get("max_steps") is None:
                budget = sum(task_horizon(t) for t in chain.budget_tasks)
            every = int(self.cfg.get("log_every", 0))
            logger = StateLogger(env, every=every,
                                 fixtures=chain.fixtures if chain else ()) if every else None
            record: Dict[str, Any] = {"checkpoint": checkpoint, "mode": cond["mode"],
                                      "split": self.cfg.get("split", "target"),
                                      "budget": budget, "replan_steps": replan,
                                      "noise_seed": noise_seed, "git_commit": self.commit}

            if cond["mode"] == "chain":
                result = run_chain(env, policy, obs, chain, budget=budget, replan_steps=replan,
                                   variant=cond.get("variant", "official"), after_step=logger)
                record.update(result.record())
                record["success"] = result.strict_success
                final_step, final_obs = result.steps, result.obs
            else:
                sentence = cond.get("instruction")
                sentence = fill_objects(sentence, env) if sentence else \
                    read_task_instruction(obs, allow_generic_annotation=False)
                watched, hook = watch_stages(env, chain) if chain is not None else (None, None)
                r = run_rollout(env, policy, obs, sentence, max_steps=budget,
                                replan_steps=replan, after_step=chain_hooks(logger, hook))
                record.update({"sentence": sentence, "steps": r.steps, "outcome": r.outcome,
                               "success": bool(r.success or episode_success(env, r.info))})
                if watched is not None:
                    firsts = watched["first_done"]
                    record.update({"stage_first_done": firsts,
                                   "stages_completed": sum(x is not None for x in firsts)})
                final_step, final_obs = r.steps, r.obs

            if chain is not None and chain.extra is not None:
                record["extra"] = chain.extra(env)
            if logger is not None:
                logger.record(final_step, final_obs)
                write_jsonl(self.store.path(spec, ".states.jsonl"), logger.rows)
            return record
        finally:
            env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out-root", type=Path, default=Path("outputs/grids"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    validate(cfg)
    store = ResultStore(args.out_root / cfg["name"])
    specs = expand_grid([c["name"] for c in cfg["conditions"]], cfg["tasks"],
                        cfg["seeds"], int(cfg.get("reps", 1)))
    (store.root).mkdir(parents=True, exist_ok=True)
    (store.root / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    if args.dry_run:
        todo = [s for s in specs if not store.done(s)]
        print(f"{len(specs)} episodes, {len(todo)} to run; first: "
              f"{[s.key for s in todo[:3]]}")
        return
    counts = run_grid(specs, EpisodeRunner(cfg, store, args.device), store, limit=args.limit)
    print(f"[grid] done this call: {counts}")


if __name__ == "__main__":
    main()
