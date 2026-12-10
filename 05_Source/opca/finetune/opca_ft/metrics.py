"""Completion metrics and paired statistics. Standard library only.

exact_match       the completion equals the reference after trailing whitespace is removed from
                  every line (an IDE shows the same text either way)
edit_similarity   1 - Levenshtein(completion, reference) / max(len): partial credit, the usual
                  companion metric for code completion (CodeXGLUE, RepoBench)
paired_bootstrap  95% interval of the mean difference between two systems scored on the same items
"""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple


def normalize(s: str) -> str:
    return "\n".join(line.rstrip() for line in s.strip("\n").split("\n")).rstrip()


def truncate_like(completion: str, reference: str) -> str:
    """Keeps as many lines of the completion as the reference has: an IDE suggestion is judged on
    the lines it was asked for, not on what the model writes after them."""
    n = reference.count("\n") + 1
    return "\n".join(completion.split("\n")[:n])


def exact_match(completion: str, reference: str) -> float:
    return 1.0 if normalize(truncate_like(completion, reference)) == normalize(reference) else 0.0


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_similarity(completion: str, reference: str) -> float:
    a = normalize(truncate_like(completion, reference))
    b = normalize(reference)
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def paired_bootstrap(a: Sequence[float], b: Sequence[float], iters: int = 10000, seed: int = 0) -> Dict[str, float]:
    """Mean of (b - a) with a 95% percentile interval, resampling items. p_le_zero is the share of
    resamples in which b did not beat a (a one-sided bootstrap p-value for "b > a")."""
    assert len(a) == len(b) and len(a) > 0
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = []
    for _ in range(iters):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return {"delta": mean(d), "ci_low": means[int(0.025 * iters)], "ci_high": means[int(0.975 * iters) - 1],
            "p_le_zero": sum(1 for m in means if m <= 0) / iters, "n": n}


def mcnemar(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Exact two-sided McNemar test for paired pass/fail outcomes (b vs a)."""
    only_a = sum(1 for x, y in zip(a, b) if x >= 0.5 > y)
    only_b = sum(1 for x, y in zip(a, b) if y >= 0.5 > x)
    n = only_a + only_b
    if n == 0:
        return {"only_base": 0, "only_tuned": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    # P(X <= k) for X ~ Binomial(n, 0.5), doubled.
    from math import comb
    tail = sum(comb(n, i) for i in range(k + 1)) / 2.0**n
    return {"only_base": only_a, "only_tuned": only_b, "p_value": min(1.0, 2 * tail)}


def summarize(rows: List[Dict], key: str) -> Tuple[float, int]:
    vals = [r[key] for r in rows]
    return mean(vals), len(vals)
