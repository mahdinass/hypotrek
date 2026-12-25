"""PyTorch estimators: sklearn compatibility, determinism, export, and use inside a study."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from conftest import wait_done  # noqa: E402

from hypotrek.lab import Lab, compute_report  # noqa: E402
from hypotrek.lab.models import catalog_view  # noqa: E402
from hypotrek.lab.torch_models import (  # noqa: E402
    TorchClassifier,
    TorchMLPClassifier,
    TorchMLPRegressor,
    device_report,
)


def two_moons(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.datasets import make_moons

    return make_moons(n_samples=n, noise=0.2, random_state=seed)


def small_net(n_in: int, n_out: int) -> torch.nn.Module:
    return torch.nn.Sequential(torch.nn.Linear(n_in, 16), torch.nn.Tanh(), torch.nn.Linear(16, n_out))


def test_mlp_classifier_learns_and_is_deterministic() -> None:
    from sklearn.base import clone
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    X, y = two_moons()
    Xtr, ytr, Xte, yte = X[:400], y[:400], X[400:], y[400:]
    m = TorchMLPClassifier(hidden_sizes=[32, 16], max_epochs=60, device="cpu", random_state=1).fit(Xtr, ytr)
    p = m.predict_proba(Xte)
    assert p.shape == (200, 2) and np.allclose(p.sum(axis=1), 1)
    auc = roc_auc_score(yte, p[:, 1])
    linear = roc_auc_score(yte, LogisticRegression().fit(Xtr, ytr).predict_proba(Xte)[:, 1])
    assert auc > linear  # the moons are not linearly separable
    again = clone(m).fit(Xtr, ytr).predict_proba(Xte)
    assert np.array_equal(p, again)
    assert set(m.predict(Xte)) <= {0, 1}
    assert 1 <= m.n_epochs_ <= 60


def test_string_labels_multiclass_and_pickle() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3)).astype(np.float32)
    y = np.array(["a", "b", "c"])[np.argmax(X, axis=1)]
    m = TorchClassifier(module=small_net, max_epochs=40, device="cpu", random_state=0).fit(X, y)
    assert list(m.classes_) == ["a", "b", "c"]
    assert (m.predict(X) == y).mean() > 0.8
    restored = pickle.loads(pickle.dumps(m))  # our own object, round-tripped in memory
    assert np.array_equal(restored.predict_proba(X), m.predict_proba(X))


def test_model_fitted_on_a_missing_device_still_predicts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Found on a real GPU: a model fitted with device="cuda" failed to predict where no GPU was
    visible. Simulated here by pretending the saved device was CUDA on a machine without it."""
    X, y = two_moons(300)
    m = TorchMLPClassifier(max_epochs=5, device="cpu", random_state=0).fit(X, y)
    m.device, m.device_ = "cuda", "cuda"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    restored = pickle.loads(pickle.dumps(m))
    assert restored.device_ == "cpu"
    assert restored.predict_proba(X).shape == (300, 2)


def test_regressor_and_input_checks() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(500, 2))
    y = np.sin(X[:, 0]) * 10 + X[:, 1] + 100
    m = TorchMLPRegressor(max_epochs=150, device="cpu", random_state=0).fit(X[:400], y[:400])
    rmse = np.sqrt(np.mean((m.predict(X[400:]) - y[400:]) ** 2))
    assert rmse < np.std(y[400:]) / 2
    with pytest.raises(ValueError, match="finite"):
        m.predict(np.array([[np.nan, 0.0]]))


def test_device_reports() -> None:
    rep = device_report()
    assert rep["torch"] == torch.__version__
    assert rep["default_device"] in ("cpu", "cuda", "mps")
    assert compute_report()["cpu_threads"] >= 1


@pytest.mark.slow
def test_torch_mlp_in_a_study_and_export(lab: Lab, tmp_path: Path) -> None:
    X, y = two_moons(500)
    df = pd.DataFrame(X, columns=["x1", "x2"]).assign(label=y)
    src = tmp_path / "moons.csv"
    df.to_csv(src, index=False)
    reg = lab.register_dataset("moons", str(src), target="label", folds=3, repeats=1)
    sid = lab.create_study("moons", "Fit a network", reg["dataset_id"])["study_id"]
    assert any(m["name"] == "torch_mlp" and m["available"] for m in catalog_view("binary"))
    run = lab.run_experiment(
        sid, "net", model="torch_mlp", params={"hidden_sizes": [32, 16], "max_epochs": 50, "device": "cpu"}
    )
    out = wait_done(lab, run["run_id"])
    assert out["status"] == "succeeded", out
    assert out["metrics"][out["primary_metric"]]["mean"] > 0.9
    exported = wait_done(lab, lab.export_model(run["run_id"], wait_seconds=0)["model_id"])
    assert exported["status"] == "succeeded", exported
    res = lab.predict(exported["model_id"], df.drop(columns="label").head(25), str(tmp_path / "p.csv"))
    assert len(pd.read_csv(res["output"])) == 25
    assert lab.verify()["ok"]
