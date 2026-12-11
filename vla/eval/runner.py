"""Resumable episode grids.

An experiment is a grid of episodes: condition x task x seed x repetition.
Each finished episode is written to its own json file the moment it ends, so a
Colab disconnect loses at most the episode in flight. Re-running the same grid
skips every episode that already has a result file.

    store = ResultStore("outputs/grids/p0_baseline")
    specs = expand_grid(conditions=["A1", "A3"], tasks=["DeliverStraw"], seeds=range(50))
    run_grid(specs, run_one_episode, store)

`run_one_episode(spec) -> dict` does the simulator work; this module knows
nothing about GR00T or RoboCasa, which keeps it testable on a laptop.
An episode that raises is logged to errors.jsonl and NOT marked done, so the
next run retries it.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence


@dataclass(frozen=True)
class EpisodeSpec:
    condition: str
    task: str
    seed: int
    rep: int = 0

    @property
    def key(self) -> str:
        return f"{self.condition}/{self.task}/seed{self.seed:04d}_rep{self.rep}"


def expand_grid(conditions: Sequence[str], tasks: Sequence[str], seeds: Iterable[int],
                reps: int = 1) -> List[EpisodeSpec]:
    """Every combination, ordered condition-major so one checkpoint loads once."""
    seeds = list(seeds)
    return [EpisodeSpec(c, t, int(s), r)
            for c in conditions for t in tasks for s in seeds for r in range(reps)]


class ResultStore:
    """One json file per finished episode under `root/<condition>/<task>/`."""

    def __init__(self, root: os.PathLike) -> None:
        self.root = Path(root)

    def path(self, spec: EpisodeSpec, suffix: str = ".json") -> Path:
        return self.root / (spec.key + suffix)

    def done(self, spec: EpisodeSpec) -> bool:
        return self.path(spec).exists()

    def save(self, spec: EpisodeSpec, record: Dict[str, Any]) -> Path:
        """Atomic write: a crash mid-write never leaves a half file that counts as done."""
        target = self.path(spec)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, target)
        return target

    def log_error(self, spec: EpisodeSpec, message: str) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "errors.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**asdict(spec), "time": time.time(), "error": message}) + "\n")

    def records(self) -> Iterator[Dict[str, Any]]:
        for path in sorted(self.root.rglob("*.json")):
            try:
                yield json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue


def run_grid(
    specs: Sequence[EpisodeSpec],
    run_one: Callable[[EpisodeSpec], Dict[str, Any]],
    store: ResultStore,
    *,
    limit: Optional[int] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, int]:
    """Run every spec without a result file; returns counts of ran / skipped / failed.

    `limit` caps the episodes run in this call (handy to fit a Colab session).
    """
    counts = {"ran": 0, "skipped": 0, "failed": 0}
    todo = [s for s in specs if not store.done(s)]
    counts["skipped"] = len(specs) - len(todo)
    log(f"[grid] {len(specs)} episodes, {counts['skipped']} already done, {len(todo)} to run")
    for i, spec in enumerate(todo):
        if limit is not None and counts["ran"] + counts["failed"] >= limit:
            log(f"[grid] limit {limit} reached; re-run to continue")
            break
        start = time.time()
        try:
            record = run_one(spec)
        except Exception:  # noqa: BLE001 - one bad episode must not end the grid
            store.log_error(spec, traceback.format_exc(limit=8))
            counts["failed"] += 1
            log(f"[grid] {i + 1}/{len(todo)} {spec.key} FAILED (logged, will retry)")
            continue
        record = {**asdict(spec), **record, "wall_seconds": round(time.time() - start, 1)}
        store.save(spec, record)
        counts["ran"] += 1
        log(f"[grid] {i + 1}/{len(todo)} {spec.key} success={record.get('success')} "
            f"({record['wall_seconds']}s)")
    return counts
