"""Metrics computed by trusted code from predictions and held-back labels.

Implemented with NumPy only so the trusted worker starts quickly; the test
suite checks every metric against scikit-learn's reference implementation.
"""

from __future__ import annotations

import numpy as np

# name -> (tasks, higher_is_better, description)
METRICS: dict[str, tuple[tuple[str, ...], bool, str]] = {
    "roc_auc": (("binary", "multiclass"), True, "ROC AUC (one-vs-rest macro for multiclass)"),
    "accuracy": (("binary", "multiclass"), True, "Accuracy"),
    "balanced_accuracy": (("binary", "multiclass"), True, "Balanced accuracy"),
    "f1_macro": (("binary", "multiclass"), True, "Macro-averaged F1"),
    "log_loss": (("binary", "multiclass"), False, "Log loss (cross-entropy)"),
    "brier": (("binary",), False, "Brier score"),
    "rmse": (("regression",), False, "Root mean squared error"),
    "mae": (("regression",), False, "Mean absolute error"),
    "r2": (("regression",), True, "Coefficient of determination"),
}

DEFAULT_METRIC = {"binary": "roc_auc", "multiclass": "log_loss", "regression": "rmse"}


def metrics_for(task: str) -> list[str]:
    return [m for m, (tasks, _, _) in METRICS.items() if task in tasks]


def higher_is_better(metric: str) -> bool:
    return METRICS[metric][1]


def _rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based), equivalent to scipy.stats.rankdata(method='average')."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), dtype=float)
    boundaries = np.concatenate(([0], np.flatnonzero(np.diff(xs)) + 1, [len(xs)]))
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[lo:hi]] = (lo + hi + 1) / 2.0
    return ranks


def binary_auc(y: np.ndarray, score: np.ndarray) -> float:
    pos = y == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(score)
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute(task: str, y: np.ndarray, pred: np.ndarray, n_classes: int | None = None) -> dict[str, float]:
    """All metrics for a task. ``pred`` is class probabilities (n, K) or regression values (n,)."""
    y = np.asarray(y)
    pred = np.asarray(pred, dtype=float)
    out: dict[str, float] = {}
    if task == "regression":
        y = y.astype(float)
        err = pred - y
        out["rmse"] = float(np.sqrt(np.mean(err**2)))
        out["mae"] = float(np.mean(np.abs(err)))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        out["r2"] = float(1.0 - np.sum(err**2) / ss_tot) if ss_tot > 0 else float("nan")
        return out

    y = y.astype(int)
    k = n_classes or pred.shape[1]
    proba = np.clip(pred, 1e-15, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    hard = proba.argmax(axis=1)
    out["accuracy"] = float(np.mean(hard == y))

    recalls, f1s = [], []
    for c in range(k):
        tp = float(np.sum((hard == c) & (y == c)))
        support = float(np.sum(y == c))
        predicted = float(np.sum(hard == c))
        if support > 0:
            recalls.append(tp / support)
        precision = tp / predicted if predicted > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1s.append(0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall))
    out["balanced_accuracy"] = float(np.mean(recalls)) if recalls else float("nan")
    out["f1_macro"] = float(np.mean(f1s))
    out["log_loss"] = float(-np.mean(np.log(proba[np.arange(len(y)), y])))
    if task == "binary":
        out["brier"] = float(np.mean((proba[:, 1] - (y == 1)) ** 2))
        out["roc_auc"] = binary_auc(y, proba[:, 1])
    else:
        aucs = [
            binary_auc((y == c).astype(int), proba[:, c]) for c in range(k) if 0 < np.sum(y == c) < len(y)
        ]
        out["roc_auc"] = float(np.mean(aucs)) if aucs else float("nan")
    return out


def single(metric: str, task: str, y: np.ndarray, pred: np.ndarray, n_classes: int | None = None) -> float:
    """One metric, computed without the others where that is cheaper."""
    if metric == "roc_auc" and task == "binary":
        return binary_auc(np.asarray(y).astype(int), np.asarray(pred, dtype=float)[:, 1])
    if metric == "rmse" and task == "regression":
        err = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
        return float(np.sqrt(np.mean(err**2)))
    return compute(task, y, pred, n_classes)[metric]
