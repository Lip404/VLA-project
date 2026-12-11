"""Summarise a grid written by run_eval_grid.py: rates, 95% intervals, paired tests.

Usage (project root, any machine):

    python scripts/eval/summarize_eval_grid.py outputs/grids/p0_baseline
    python scripts/eval/summarize_eval_grid.py outputs/grids/p3 --key relaxed_success \
        --pair A3_official,C1_whole
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vla.eval.runner import ResultStore
from vla.eval.stats import mcnemar_exact_p, paired_counts, summarize


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("grid_dir", type=Path)
    ap.add_argument("--key", default="success",
                    help="success (strict), relaxed_success, ... any boolean record field")
    ap.add_argument("--pair", action="append", default=[],
                    help="CONDITION_A,CONDITION_B for a paired McNemar comparison")
    args = ap.parse_args()

    records = [r for r in ResultStore(args.grid_dir).records() if "condition" in r]
    print(f"{len(records)} episodes in {args.grid_dir}  (key: {args.key})\n")
    print(f"{'condition':<22}{'task':<26}{'n':>4}{'rate':>8}  95% CI")
    for row in summarize(records, key=args.key):
        lo, hi = row["ci95"]
        print(f"{row['condition']:<22}{row['task']:<26}{row['n']:>4}{row['rate']:>8.2f}"
              f"  [{lo:.2f}, {hi:.2f}]")
    for pair in args.pair:
        a, b = pair.split(",")
        c = paired_counts(records, a, b, key=args.key)
        p = mcnemar_exact_p(c["a_only"], c["b_only"])
        print(f"\n{a} vs {b}: {c}  exact McNemar p = {p:.4f}")


if __name__ == "__main__":
    main()
