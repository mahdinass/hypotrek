from __future__ import annotations

import numpy as np
import pytest
from sklearn import metrics as skm

from hypotrek.lab import metrics, stats


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


def test_binary_metrics_match_sklearn(rng: np.random.Generator) -> None:
    y = rng.integers(0, 2, 300)
    p1 = np.clip(0.6 * y + rng.normal(0.2, 0.25, 300), 0.01, 0.99)
    p1[:20] = 0.5  # ties
    proba = np.column_stack([1 - p1, p1])
    m = metrics.compute("binary", y, proba, 2)
    assert m["roc_auc"] == pytest.approx(skm.roc_auc_score(y, p1))
    assert m["accuracy"] == pytest.approx(skm.accuracy_score(y, proba.argmax(1)))
    assert m["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y, proba.argmax(1)))
    assert m["f1_macro"] == pytest.approx(skm.f1_score(y, proba.argmax(1), average="macro"))
    assert m["log_loss"] == pytest.approx(skm.log_loss(y, proba))
    assert m["brier"] == pytest.approx(skm.brier_score_loss(y, p1))


def test_multiclass_metrics_match_sklearn(rng: np.random.Generator) -> None:
    y = rng.integers(0, 3, 400)
    logits = rng.normal(size=(400, 3))
    logits[np.arange(400), y] += 1.5
    proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    m = metrics.compute("multiclass", y, proba, 3)
    assert m["roc_auc"] == pytest.approx(skm.roc_auc_score(y, proba, multi_class="ovr", average="macro"))
    assert m["log_loss"] == pytest.approx(skm.log_loss(y, proba))
    assert m["f1_macro"] == pytest.approx(skm.f1_score(y, proba.argmax(1), average="macro"))


def test_regression_metrics_match_sklearn(rng: np.random.Generator) -> None:
    y = rng.normal(size=200)
    pred = y + rng.normal(scale=0.5, size=200)
    m = metrics.compute("regression", y, pred)
    assert m["rmse"] == pytest.approx(np.sqrt(skm.mean_squared_error(y, pred)))
    assert m["mae"] == pytest.approx(skm.mean_absolute_error(y, pred))
    assert m["r2"] == pytest.approx(skm.r2_score(y, pred))


def test_corrected_test_is_more_conservative_than_naive() -> None:
    a = [0.80, 0.82, 0.81, 0.83, 0.80, 0.82, 0.81, 0.84, 0.80, 0.82]
    b = [0.79, 0.81, 0.80, 0.81, 0.80, 0.80, 0.80, 0.82, 0.79, 0.81]
    res = stats.corrected_paired_test(a, b, n_train=400, n_val=100, higher_is_better=True)
    d = np.subtract(a, b)
    naive_se = d.std(ddof=1) / np.sqrt(len(d))
    corrected_se = (res["ci_high"] - res["improvement_mean"]) / 2.262  # t(0.975, 9)
    assert corrected_se > naive_se
    assert res["improvement_mean"] == pytest.approx(d.mean())
    assert res["folds_won"] == 9


def test_orientation_for_lower_is_better() -> None:
    a = [1.0, 1.1, 0.9, 1.0]  # candidate RMSE (lower)
    b = [1.5, 1.6, 1.4, 1.5]
    res = stats.corrected_paired_test(a, b, 100, 25, higher_is_better=False)
    assert res["improvement_mean"] > 0


@pytest.mark.parametrize(
    "expect,lo,hi,m,verdict",
    [
        ("improvement", 0.02, 0.05, 0.01, "supported"),
        ("improvement", -0.03, -0.01, 0.0, "refuted"),
        ("improvement", 0.001, 0.02, 0.01, "inconclusive"),
        ("improvement", -0.002, 0.008, 0.01, "refuted"),
        ("degradation", -0.05, -0.02, 0.01, "supported"),
        ("no_improvement", -0.01, 0.004, 0.005, "supported"),
        ("no_improvement", 0.01, 0.03, 0.005, "refuted"),
    ],
)
def test_decide(expect: str, lo: float, hi: float, m: float, verdict: str) -> None:
    assert stats.decide(expect, lo, hi, m) == verdict


def test_holm() -> None:
    adj = stats.holm_adjust([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
