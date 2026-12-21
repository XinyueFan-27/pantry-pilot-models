"""Descriptive statistics and agreement for judge outputs."""

import math
import random
from collections import Counter
from collections.abc import Sequence
from statistics import mean

from .judge_prompts import CRITERIA, DIMENSIONS


def _bootstrap(values: list[int]) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(13)
    size = len(values)
    estimates = sorted(sum(rng.choices(values, k=size)) / size for _ in range(2000))
    return [estimates[49], estimates[1949]]


def pairwise_summary(rows: Sequence[dict], label_a: str, label_b: str) -> dict:
    """Summarize resolved outcomes from the first label's perspective."""
    result = {}
    for key in CRITERIA:
        verdicts = Counter(row["verdict"][key] for row in rows)
        wins, losses = verdicts[label_a], verdicts[label_b]
        values = [{label_a: 1, label_b: -1, "tie": 0}[row["verdict"][key]] for row in rows]
        result[key] = {
            "wins": wins, "ties": verdicts["tie"], "losses": losses,
            "win_rate": wins / (wins + losses) if wins + losses else None,
            "consistency_rate": mean(row["consistent"][key] for row in rows) if rows else None,
            "bootstrap_ci": _bootstrap(values),
        }
    return result


def rating_summary(rows: Sequence[dict]) -> dict:
    """Summarize the mean rating and its percentile interval per dimension."""
    result = {}
    for key in DIMENSIONS:
        values = [row[key] for row in rows]
        result[key] = {"mean": mean(values) if values else None, "bootstrap_ci": _bootstrap(values)}
    return result


def _kappa(observed: float, expected: float) -> float | None:
    return (observed - expected) / (1 - expected) if expected != 1 else None


def cohen_kappa(labels1: Sequence[str], labels2: Sequence[str]) -> float | None:
    """Compute unweighted Cohen's kappa, or None when undefined."""
    pairs = list(zip(labels1, labels2, strict=True))
    if not pairs:
        return None
    left, right = Counter(labels1), Counter(labels2)
    return _kappa(
        mean(a == b for a, b in pairs),
        sum(count * right[key] for key, count in left.items()) / len(pairs) ** 2,
    )


def _ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and values[ordered[start]] == values[ordered[end]]:
            end += 1
        for index in ordered[start:end]:
            ranks[index] = (start + 1 + end) / 2
        start = end
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Compute Pearson correlation of average ranks."""
    if len(x) != len(y):
        raise ValueError("Spearman requires paired observations")
    if len(x) < 2:
        return None
    midpoint = (len(x) + 1) / 2
    left = [rank - midpoint for rank in _ranks(x)]
    right = [rank - midpoint for rank in _ranks(y)]
    scale = math.sqrt(sum(a * a for a in left) * sum(b * b for b in right))
    return sum(a * b for a, b in zip(left, right)) / scale if scale else None


def fleiss_kappa(table: Sequence[Sequence[int]]) -> float | None:
    """Compute Fleiss' kappa from item-by-category counts."""
    if not table:
        return None
    counts = list(zip(*table, strict=True))
    raters = sum(table[0])
    if any(sum(row) != raters or any(count < 0 for count in row) for row in table):
        raise ValueError("Fleiss' kappa requires equal rater counts and nonnegative cells")
    if raters < 2:
        return None
    total = len(table) * raters
    return _kappa(
        sum(count * (count - 1) for row in table for count in row) / (total * (raters - 1)),
        sum(sum(column) ** 2 for column in counts) / total ** 2,
    )
