"""Small statistics for success rates: Wilson intervals and paired counts.

Kept dependency-free (no scipy) so summaries run anywhere.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple

Z95 = 1.959963984540054


def wilson_interval(successes: int, n: int, z: float = Z95) -> Tuple[float, float]:
    """95% Wilson score interval for a binomial rate; (0, 1) when n == 0."""
    if n <= 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(records: Iterable[Dict[str, Any]], key: str = "success",
              by: Tuple[str, ...] = ("condition", "task")) -> List[Dict[str, Any]]:
    """Success rate with a Wilson 95% interval per group."""
    groups: Dict[Tuple, List[bool]] = defaultdict(list)
    for rec in records:
        if rec.get(key) is None:
            continue
        groups[tuple(rec.get(b) for b in by)].append(bool(rec[key]))
    rows = []
    for group, outcomes in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        k, n = sum(outcomes), len(outcomes)
        lo, hi = wilson_interval(k, n)
        rows.append({**dict(zip(by, group)), "n": n, "successes": k,
                     "rate": k / n, "ci95": (round(lo, 3), round(hi, 3))})
    return rows


def paired_counts(records: Iterable[Dict[str, Any]], cond_a: str, cond_b: str,
                  key: str = "success", task: Optional[str] = None) -> Dict[str, int]:
    """Discordant-pair counts for a McNemar test, pairing episodes by (task, seed, rep).

    b = a succeeded and b failed; c = a failed and b succeeded. With
    stochastic sampling the pairing is by scene only, so prefer several reps per
    seed and a cluster bootstrap for the headline number.
    """
    outcome: Dict[Tuple, Dict[str, bool]] = defaultdict(dict)
    for rec in records:
        if task is not None and rec.get("task") != task:
            continue
        if rec.get("condition") in (cond_a, cond_b) and rec.get(key) is not None:
            pair = (rec.get("task"), rec.get("seed"), rec.get("rep", 0))
            outcome[pair][rec["condition"]] = bool(rec[key])
    counts = {"pairs": 0, "both": 0, "neither": 0, "a_only": 0, "b_only": 0}
    for res in outcome.values():
        if cond_a in res and cond_b in res:
            counts["pairs"] += 1
            a, b = res[cond_a], res[cond_b]
            counts["both" if a and b else "neither" if not (a or b)
                   else "a_only" if a else "b_only"] += 1
    return counts


def mcnemar_exact_p(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)
