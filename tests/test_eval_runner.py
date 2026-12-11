"""Resumable grid runner and success-rate statistics."""

from __future__ import annotations

import json

import pytest

from vla.eval.runner import EpisodeSpec, ResultStore, expand_grid, run_grid
from vla.eval.stats import mcnemar_exact_p, paired_counts, summarize, wilson_interval


def test_expand_grid_is_condition_major():
    specs = expand_grid(["A", "B"], ["T"], range(2), reps=2)
    assert len(specs) == 8
    assert [s.condition for s in specs[:4]] == ["A"] * 4
    assert specs[0].key == "A/T/seed0000_rep0"


def test_resume_skips_done_and_retries_failures(tmp_path):
    store = ResultStore(tmp_path)
    specs = expand_grid(["A"], ["T"], range(4))
    calls = []

    def flaky(spec):
        calls.append(spec.seed)
        if spec.seed == 2 and calls.count(2) == 1:
            raise RuntimeError("colab hiccup")
        return {"success": spec.seed % 2 == 0}

    first = run_grid(specs, flaky, store, log=lambda m: None)
    assert first == {"ran": 3, "skipped": 0, "failed": 1}
    assert "colab hiccup" in (tmp_path / "errors.jsonl").read_text()

    second = run_grid(specs, flaky, store, log=lambda m: None)
    assert second == {"ran": 1, "skipped": 3, "failed": 0}
    assert calls == [0, 1, 2, 3, 2]
    saved = json.loads(store.path(EpisodeSpec("A", "T", 2)).read_text())
    assert saved["success"] is True and saved["condition"] == "A" and "wall_seconds" in saved


def test_limit_stops_early(tmp_path):
    counts = run_grid(expand_grid(["A"], ["T"], range(5)), lambda s: {"success": True},
                      ResultStore(tmp_path), limit=2, log=lambda m: None)
    assert counts["ran"] == 2


def test_no_tmp_file_left_behind(tmp_path):
    store = ResultStore(tmp_path)
    store.save(EpisodeSpec("A", "T", 0), {"success": True})
    assert not list(tmp_path.rglob("*.tmp"))


def test_wilson_interval():
    lo, hi = wilson_interval(0, 0)
    assert (lo, hi) == (0.0, 1.0)
    lo, hi = wilson_interval(20, 50)
    assert lo == pytest.approx(0.276, abs=1e-3) and hi == pytest.approx(0.538, abs=1e-3)


def test_summarize_and_pairs():
    recs = [{"condition": c, "task": "T", "seed": s, "rep": 0, "success": ok}
            for c, s, ok in [("A", 0, True), ("A", 1, False), ("A", 2, True),
                             ("B", 0, True), ("B", 1, True), ("B", 2, False),
                             ("B", 3, None)]]
    rows = summarize(recs)
    assert [(r["condition"], r["n"], r["successes"]) for r in rows] == [("A", 3, 2), ("B", 3, 2)]
    assert paired_counts(recs, "A", "B") == {"pairs": 3, "both": 1, "neither": 0,
                                              "a_only": 1, "b_only": 1}


def test_mcnemar_exact():
    assert mcnemar_exact_p(0, 0) == 1.0
    assert mcnemar_exact_p(1, 1) == 1.0
    assert mcnemar_exact_p(10, 0) == pytest.approx(2 / 1024)
