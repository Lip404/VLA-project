"""
capture_robocasa_atomic_instructions.py

One-off data-collection tool: reset every RoboCasa atomic task through the gym
wrapper, read the official task-description string the frozen GR00T N1.5
checkpoint was conditioned on, and write it back into the atomic instruction
catalog (`scripts/sim/robocasa_atomic_instruction_catalog.json`).

This is NOT part of the runtime pipeline. It runs once on the card after the
environment is verified, then the filled catalog gets committed.

Usage (on the card, inside `robocasa_env`, from the project root):

    export MUJOCO_GL=glx
    xvfb-run -a -s "-screen 0 1280x1024x24" python \
        scripts/eval/capture_robocasa_atomic_instructions.py \
        --catalog scripts/sim/robocasa_atomic_instruction_catalog.json

Notes:
  - Each reset resamples the scene, so several seeds are sampled per task to
    detect whether the instruction text varies with object layout.
  - A task that fails to build or reset records its error and is skipped; no
    instruction string is ever invented.
  - The catalog is backed up to `<name>.bak` before being overwritten.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

# Allow running this file directly: put the project root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym  # noqa: F401  (registers robocasa envs on import)
import robocasa  # noqa: F401

# Single source of truth for the language key, shared with the adapter.
from scripts.sim.system1_gr00t_n15_atomic import LANGUAGE_KEY


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog",
        default="scripts/sim/robocasa_atomic_instruction_catalog.json",
        help="catalog JSON to read and fill",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="where to write the filled catalog; default overwrites --catalog",
    )
    parser.add_argument("--split", default="target", choices=["pretrain", "target"])
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="scene seeds sampled per task (variation check)",
    )
    parser.add_argument("--task", default=None, help="capture a single task only")
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument(
        "--dry-run", action="store_true", help="print results, do not write the catalog"
    )
    return parser.parse_args()


def _find_language_key_fallback(obs: Dict[str, Any]) -> Optional[str]:
    """Scan obs for any string key that looks like the task description."""
    for key, value in obs.items():
        if isinstance(key, str) and "task_description" in key and isinstance(value, str):
            return value
    return None


def capture_task(task_name: str, split: str, seeds: List[int]) -> Dict[str, Any]:
    """Reset one task under each seed and collect the instruction strings."""
    observed: List[str] = []
    errors: List[str] = []

    for seed in seeds:
        env = None
        try:
            env = gym.make(f"robocasa/{task_name}", split=split, seed=seed)
            obs, _info = env.reset()
            text = obs.get(LANGUAGE_KEY)
            if text is None:
                text = _find_language_key_fallback(obs)
            if text is None:
                errors.append(f"seed={seed}: key {LANGUAGE_KEY} missing from obs")
            else:
                observed.append(str(text).strip())
        except Exception:
            detail = traceback.format_exc(limit=1).strip().replace("\n", " | ")
            errors.append(f"seed={seed}: {detail}")
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    pass

    return {"observed": observed, "errors": errors}


def summarize(observed: List[str], errors: List[str]) -> Dict[str, Any]:
    """Collapse per-seed samples into a canonical string plus variant list."""
    unique = sorted(set(observed))
    if len(unique) == 1:
        return {"canonical": unique[0], "variants": [], "status": "ok", "errors": errors}
    if not unique:
        return {"canonical": None, "variants": [], "status": "missing", "errors": errors}
    # Most frequent sample wins; every distinct phrasing is kept for inspection.
    canonical = max(unique, key=lambda text: observed.count(text))
    return {
        "canonical": canonical,
        "variants": unique,
        "status": "varies",
        "errors": errors,
    }


def main() -> None:
    args = parse_args()

    catalog_path = Path(args.catalog)
    if not catalog_path.exists():
        raise SystemExit(f"catalog not found: {catalog_path}")

    with catalog_path.open("r", encoding="utf-8") as f:
        catalog: Dict[str, Any] = json.load(f)

    entries: List[Dict[str, Any]] = catalog.get("atomic_seen", [])
    if args.task:
        entries = [e for e in entries if e.get("task_name") == args.task]
        if not entries:
            raise SystemExit(f"task not in catalog: {args.task}")

    for entry in entries:
        task_name = entry["task_name"]
        print(f"\n[{task_name}] capturing seeds {args.seeds} ...", flush=True)

        result = capture_task(task_name, args.split, args.seeds)
        summary = summarize(result["observed"], result["errors"])

        entry["capture_status"] = summary["status"]
        if summary["canonical"]:
            entry["canonical_instruction"] = summary["canonical"]
        entry["aliases"] = entry.get("aliases") or []

        if summary["variants"]:
            entry["observed_variants"] = summary["variants"]
        else:
            entry.pop("observed_variants", None)

        if summary["errors"]:
            entry["capture_errors"] = summary["errors"]
        else:
            entry.pop("capture_errors", None)

        print(f"  status    = {summary['status']}", flush=True)
        print(f"  canonical = {summary['canonical']!r}", flush=True)
        for variant in summary["variants"]:
            print(f"  variant   = {variant!r}", flush=True)
        for err in summary["errors"]:
            print(f"  error     = {err}", flush=True)

    filled = sum(1 for e in entries if e.get("canonical_instruction"))
    print(f"\ncaptured {filled}/{len(entries)} entries", flush=True)

    if args.dry_run:
        print("dry run: catalog not written", flush=True)
        return

    out_path = Path(args.output) if args.output else catalog_path
    if out_path == catalog_path and not args.no_backup and catalog_path.exists():
        backup_path = catalog_path.with_name(catalog_path.name + ".bak")
        shutil.copy2(catalog_path, backup_path)
        print(f"backup written: {backup_path}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(f"catalog written: {out_path}", flush=True)


if __name__ == "__main__":
    main()
