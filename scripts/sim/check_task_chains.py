"""Check the oracle chain specs in the simulator before any policy runs.

No GR00T weights, no GPU policy: only the env. For each chain and seed it
resets the composite env and prints both sentence variants, every stage
predicate at reset (all should be False) and the env's own success (False).
`--check-side` also validates `drawer_side_from_robot` against OpenDrawer's
own `drawer_side` word, which DeliverStraw's stage-1 sentence depends on.

Usage (project root, simulator installed):

    export MUJOCO_GL=egl
    python -u scripts/sim/check_task_chains.py --seeds 0,1,2 --check-side
    python -u scripts/sim/check_task_chains.py --chains DeliverStraw --seeds 0,1,2,3,4
"""

from __future__ import annotations

import argparse
import json

from vla.sim.robocasa_env import make_env, reset_env
from vla.sim.task_chains import (
    CHAINS, drawer_lateral_offset, drawer_side_from_robot, get_chain)


def check_chain(name: str, seed: int, split: str) -> dict:
    spec = get_chain(name)
    env = make_env(spec.env_name, split, seed)
    try:
        reset_env(env)
        rec = {"chain": name, "seed": seed,
               "official": spec.sentences(env, "official"),
               "edited": spec.sentences(env, "edited"),
               "stage_done_at_reset": [bool(s.done(env)) for s in spec.stages],
               "env_success_at_reset": bool(env.unwrapped._check_success())}
        if spec.extra is not None:
            rec["extra"] = spec.extra(env)
    except Exception as exc:  # noqa: BLE001
        rec = {"chain": name, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        env.close()
    rec["ok"] = "error" not in rec and not any(rec.get("stage_done_at_reset", [True])) \
        and not rec.get("env_success_at_reset", True)
    return rec


def check_side(seed: int, split: str) -> dict:
    env = make_env("OpenDrawer", split, seed)
    try:
        reset_env(env)
        truth = env.unwrapped.drawer_side
        computed = drawer_side_from_robot(env)
        offset = round(drawer_lateral_offset(env), 3)
    finally:
        env.close()
    return {"check": "drawer_side", "seed": seed, "env": truth, "computed": computed,
            "lateral_offset": offset, "ok": truth == computed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chains", default=",".join(CHAINS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--split", default="target")
    ap.add_argument("--check-side", action="store_true")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    failures = 0
    if args.check_side:
        for seed in seeds:
            rec = check_side(seed, args.split)
            failures += not rec["ok"]
            print(json.dumps(rec), flush=True)
    for name in [c for c in args.chains.split(",") if c]:
        for seed in seeds:
            rec = check_chain(name, seed, args.split)
            failures += not rec["ok"]
            print(json.dumps(rec, ensure_ascii=False), flush=True)
    print(f"[summary] {failures} check(s) failed", flush=True)


if __name__ == "__main__":
    main()
