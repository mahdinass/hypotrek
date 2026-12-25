"""Statistics for comparing runs evaluated on identical cross-validation folds.

Fold scores from k-fold CV are not independent (training sets overlap), so a
naive paired t-test is overconfident. We use the corrected resampled t-test of
Nadeau and Bengio (2003), which inflates the variance by ``n_val / n_train``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def corrected_paired_test(
    a: list[float], b: list[float], n_train: float, n_val: float, higher_is_better: bool, alpha: float = 0.05
) -> dict[str, Any]:
    """Compare run A (candidate) to run B (reference) fold by fold.

    ``improvement`` is oriented so positive always means A is better than B.
    """
    from scipy import stats as sps

    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.shape != xb.shape or len(xa) < 2:
        raise ValueError("Need two equally long score lists with at least two folds")
    d = (xa - xb) if higher_is_better else (xb - xa)
    mask = np.isfinite(d)
    d = d[mask]
    j = len(d)
    mean = float(d.mean())
    var = float(d.var(ddof=1)) if j > 1 else 0.0
    corrected = (1.0 / j + n_val / max(n_train, 1.0)) * var
    se = math.sqrt(corrected) if corrected > 0 else 0.0
    df = j - 1
    if se == 0.0:
        t = math.inf if mean > 0 else (-math.inf if mean < 0 else 0.0)
        p = 0.0 if mean != 0 else 1.0
        half = 0.0
    else:
        t = mean / se
        p = float(2 * sps.t.sf(abs(t), df))
        half = float(sps.t.ppf(1 - alpha / 2, df) * se)
    return {
        "improvement_mean": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "confidence": 1 - alpha,
        "t_statistic": t if math.isfinite(t) else None,
        "p_value": p,
        "folds": j,
        "folds_won": int((d > 0).sum()),
        "folds_lost": int((d < 0).sum()),
        "test": "Nadeau-Bengio corrected resampled t-test (paired over identical folds)",
    }


def decide(expect: str, ci_low: float, ci_high: float, min_effect: float) -> str:
    """Map a confidence interval on the oriented improvement to a verdict.

    * ``improvement``: supported if the whole interval exceeds ``min_effect``,
      refuted if the whole interval is below it, otherwise inconclusive.
    * ``degradation``: mirror image around ``-min_effect``.
    * ``no_improvement``: supported if the interval excludes improvements larger
      than ``min_effect`` (an equivalence-style test), refuted if it lies wholly above.
    """
    m = abs(min_effect)
    if expect == "improvement":
        if ci_low > m:
            return "supported"
        if ci_high < m:
            return "refuted"
        return "inconclusive"
    if expect == "degradation":
        if ci_high < -m:
            return "supported"
        if ci_low > -m:
            return "refuted"
        return "inconclusive"
    if expect == "no_improvement":
        if ci_high <= m:
            return "supported"
        if ci_low > m:
            return "refuted"
        return "inconclusive"
    raise ValueError(f"Unknown expectation '{expect}'")


def holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
