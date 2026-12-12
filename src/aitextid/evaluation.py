"""Dependency-free evaluation metrics."""

from __future__ import annotations

from typing import Sequence


def auc(y: Sequence[int], s: Sequence[float]) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (ties count half)."""
    pos = [v for t, v in zip(y, s) if t == 1]
    neg = [v for t, v in zip(y, s) if t == 0]
    if not pos or not neg:
        return float("nan")
    # rank-based O(n log n)
    pairs = sorted((v, t) for t, v in zip(y, s))
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        rank_sum += avg_rank * sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        i = j + 1
    u = rank_sum - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


def tpr_at_fpr(y: Sequence[int], s: Sequence[float], max_fpr: float) -> float:
    """Highest TPR reachable with a threshold whose FPR <= max_fpr."""
    neg = sorted((v for t, v in zip(y, s) if t == 0), reverse=True)
    pos = [v for t, v in zip(y, s) if t == 1]
    if not pos or not neg:
        return float("nan")
    allowed = int(max_fpr * len(neg))  # negatives allowed at/above threshold
    # threshold strictly above the (allowed)-th highest negative score
    thr = neg[allowed] if allowed < len(neg) else float("-inf")
    return sum(1 for v in pos if v > thr) / len(pos)
