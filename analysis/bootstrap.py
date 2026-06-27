"""Bootstrap confidence intervals and paired statistical tests."""

from __future__ import annotations

import numpy as np
from scipy import stats


def bootstrap_ci(
    values: list[float] | list[bool],
    n_bootstrap: int = 10000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    arr = np.array(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    point = float(arr.mean())
    boots = []
    for _ in range(n_bootstrap):
        sample = rng.choice(arr, size=len(arr), replace=True)
        boots.append(sample.mean())
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(boots, [alpha, 1 - alpha])
    return point, float(lo), float(hi)


def mcnemar_test(success_a: list[bool], success_b: list[bool]) -> dict:
    if len(success_a) != len(success_b):
        raise ValueError("Paired lists must have same length")
    b = sum(1 for a, bb in zip(success_a, success_b) if not a and bb)
    c = sum(1 for a, bb in zip(success_a, success_b) if a and not bb)
    if b + c == 0:
        return {"statistic": 0.0, "p_value": 1.0, "b": b, "c": c}
    try:
        from scipy.stats.contingency import mcnemar

        result = mcnemar([[0, b], [c, 0]], exact=True)
        p_value = float(result.pvalue)
        statistic = float(result.statistic)
    except Exception:
        from scipy.stats import binomtest

        result = binomtest(min(b, c), b + c, 0.5, alternative="two-sided")
        p_value = float(result.pvalue)
        statistic = float(result.statistic)
    return {"statistic": statistic, "p_value": p_value, "b": b, "c": c}


def compare_conditions(
    successes_a: list[bool],
    successes_b: list[bool],
    label_a: str,
    label_b: str,
) -> str:
    point_a, lo_a, hi_a = bootstrap_ci(successes_a)
    point_b, lo_b, hi_b = bootstrap_ci(successes_b)
    mcnemar = mcnemar_test(successes_a, successes_b)
    lines = [
        f"Comparison: {label_a} vs {label_b}",
        f"  {label_a}: {point_a:.1%} [{lo_a:.1%}, {hi_a:.1%}]",
        f"  {label_b}: {point_b:.1%} [{lo_b:.1%}, {hi_b:.1%}]",
        f"  McNemar p={mcnemar['p_value']:.4f} (b={mcnemar['b']}, c={mcnemar['c']})",
    ]
    return "\n".join(lines)
