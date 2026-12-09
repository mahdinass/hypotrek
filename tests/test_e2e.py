"""End-to-end research workflows with real worker and sandbox processes."""

from __future__ import annotations

import pytest

from conftest import make_lab, wait_done
from hypotrek.errors import BudgetExceededError, IntegrityError
from hypotrek.lab import Lab

pytestmark = pytest.mark.slow

NO_LABELS_MODEL = """
import os
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class Guarded:
    def __init__(self, schema):
        self.schema = schema
        self.inner = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))

    def fit(self, X, y):
        assert self.schema["target"] not in X.columns, "target leaked into features"
        assert "HYPOTREK_TEST_SECRET" not in os.environ, "secret leaked into sandbox"
        self.inner.fit(X, y)
        self.classes_ = self.inner.classes_
        return self

    def predict_proba(self, X):
        assert self.schema["target"] not in X.columns
        return self.inner.predict_proba(X)

    def predict(self, X):
        return self.inner.predict(X)


def build_model(params, schema):
    return Guarded(schema)
"""

NEEDS_SECRET_MODEL = """
import os
def build_model(params, schema):
    if "HYPOTREK_TEST_SECRET" not in os.environ:
        raise RuntimeError("secret is not visible in the sandbox")
    raise RuntimeError("secret is visible in the sandbox")
"""

SLEEPY_MODEL = """
import time
from sklearn.dummy import DummyClassifier
class Slow(DummyClassifier):
    def fit(self, X, y):
        time.sleep(600)
        return super().fit(X, y)
def build_model(params, schema):
    return Slow()
"""


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """One lab with a full research workflow; individual tests inspect the results."""
    import os

    os.environ["HYPOTREK_HOME"] = str(tmp_path_factory.mktemp("e2e_home"))
    os.environ["HYPOTREK_TEST_SECRET"] = "do-not-leak"
    lab = make_lab(tmp_path_factory.mktemp("e2e") / "lab", concurrency=8)
    reg = lab.register_dataset("bc", "sklearn:breast_cancer", folds=3, repeats=2)
    sid = lab.create_study(
        "Breast cancer", "Compare model families", reg["dataset_id"], budget={"max_holdout_evaluations": 1}
    )["study_id"]
    h = lab.propose_hypothesis(
        sid,
        "A regularized linear model beats the prior-only dummy baseline",
        "features are strongly informative",
        min_effect=0.05,
    )
    launched = {
        "dummy": lab.run_experiment(sid, "dummy", model="dummy", role="baseline"),
        "linear": lab.run_experiment(
            sid, "linear", model="linear", role="candidate", hypothesis_id=h["hypothesis_id"]
        ),
        "forest": lab.run_experiment(sid, "forest", model="random_forest", params={"n_estimators": 50}),
        "guarded": lab.run_experiment(sid, "guarded code", code=NO_LABELS_MODEL, compute_importance=False),
        "needs_secret": lab.run_experiment(sid, "secret probe", code=NEEDS_SECRET_MODEL),
    }
    results = {k: wait_done(lab, v["run_id"]) for k, v in launched.items() if "run_id" in v}
    return {"lab": lab, "study": sid, "hypothesis": h["hypothesis_id"], "runs": results, "launched": launched}


def test_runs_succeed_with_signed_metrics(shared: dict) -> None:
    runs = shared["runs"]
    for key in ("dummy", "linear", "forest", "guarded"):
        assert runs[key]["status"] == "succeeded", runs[key].get("error")
        assert runs[key]["signed"]
        assert len(runs[key]["fold_scores"]["roc_auc"]) == 6
    assert runs["dummy"]["metrics"]["roc_auc"]["mean"] == pytest.approx(0.5)
    assert runs["linear"]["metrics"]["roc_auc"]["mean"] > 0.95


def test_sandbox_hides_labels_and_secrets(shared: dict) -> None:
    assert shared["runs"]["guarded"]["status"] == "succeeded"
    probe = shared["runs"]["needs_secret"]
    assert probe["status"] == "failed"
    assert "secret is not visible in the sandbox" in probe["error"]


def test_permutation_importance_present(shared: dict) -> None:
    imp = shared["runs"]["linear"]["details"]["permutation_importance"]
    assert len(imp) >= 5
    assert imp[0]["importance"] >= imp[-1]["importance"]


def test_hypothesis_concluded_from_statistics(shared: dict) -> None:
    lab: Lab = shared["lab"]
    runs = shared["runs"]
    out = lab.conclude_hypothesis(
        shared["hypothesis"],
        runs["linear"]["run_id"],
        runs["dummy"]["run_id"],
        "Linear model is far above the prior",
    )
    assert out["statistical_verdict"] == "supported"
    assert out["verdict"] == "supported"
    assert not out["integrity_notes"]
    with pytest.raises(IntegrityError, match="already concluded"):
        lab.conclude_hypothesis(
            shared["hypothesis"], runs["linear"]["run_id"], runs["dummy"]["run_id"], "again"
        )


def test_override_requires_reason(shared: dict) -> None:
    lab: Lab = shared["lab"]
    runs = shared["runs"]
    h = lab.propose_hypothesis(
        shared["study"], "The dummy baseline outperforms the random forest model", "contrarian check"
    )
    with pytest.raises(IntegrityError, match="override_reason"):
        lab.conclude_hypothesis(
            h["hypothesis_id"], runs["dummy"]["run_id"], runs["forest"]["run_id"], "x", verdict="supported"
        )
    out = lab.conclude_hypothesis(h["hypothesis_id"], runs["dummy"]["run_id"], runs["forest"]["run_id"], "x")
    assert out["verdict"] == "refuted"
    assert any("Post-hoc" in n for n in out["integrity_notes"])


def test_compare_and_diagnose(shared: dict) -> None:
    lab: Lab = shared["lab"]
    runs = shared["runs"]
    cmp = lab.compare_runs(runs["forest"]["run_id"], runs["dummy"]["run_id"])
    assert cmp["ci_low"] > 0
    rid = runs["forest"]["run_id"]
    for analysis in ("errors", "slices", "calibration", "importance", "uncertainty", "folds"):
        out = lab.diagnose(rid, analysis)
        assert out["analysis"] == analysis
    errors = lab.diagnose(rid, "errors")
    assert len(errors["confusion_matrix"]["labels"]) == 2


def test_reproduction_is_exact(shared: dict) -> None:
    lab: Lab = shared["lab"]
    rep = lab.reproduce_run(shared["runs"]["forest"]["run_id"])
    out = wait_done(lab, rep["run_id"])
    assert out["replication"]["reproduced"], out["replication"]


def test_holdout_is_budgeted(shared: dict) -> None:
    lab: Lab = shared["lab"]
    runs = shared["runs"]
    with pytest.raises(IntegrityError):
        lab.holdout_evaluate(runs["linear"]["run_id"], "short")
    out = lab.holdout_evaluate(
        runs["linear"]["run_id"], "Final candidate chosen by CV evidence and simplicity."
    )
    if out["status"] != "succeeded":
        out = lab.run_status(out["holdout_eval_id"], 55)
        while out["status"] in ("queued", "running"):
            out = lab.run_status(out["holdout_eval_id"], 55)
    assert out["status"] == "succeeded", out
    assert out["holdout_metrics"]["roc_auc"] > 0.9
    with pytest.raises(BudgetExceededError):
        lab.holdout_evaluate(
            runs["forest"]["run_id"], "Trying a second model on the holdout to pick the best"
        )


def test_report_and_verify(shared: dict) -> None:
    lab: Lab = shared["lab"]
    assert lab.verify()["ok"]
    md = lab.report(shared["study"])["markdown"]
    assert "Leaderboard" in md and "Holm-adjusted" in md
    assert "Ledger verification: passed" in md


def test_timeout_and_cancel(tmp_path_factory: pytest.TempPathFactory) -> None:
    lab = make_lab(tmp_path_factory.mktemp("timeouts") / "lab")
    reg = lab.register_dataset("iris", "sklearn:iris", folds=3, repeats=1)
    sid = lab.create_study("t", "t", reg["dataset_id"], budget={"run_timeout_seconds": 60})["study_id"]
    slow = lab.run_experiment(sid, "slow", code=SLEEPY_MODEL, timeout_seconds=45)
    cancel = lab.run_experiment(sid, "cancel me", code=SLEEPY_MODEL, seed=1)
    lab.cancel_run(cancel["run_id"])
    out = wait_done(lab, slow["run_id"])
    assert out["status"] == "timeout"
    assert wait_done(lab, cancel["run_id"])["status"] == "cancelled"


def test_a_resampled_replication_uses_new_folds(shared: dict) -> None:
    lab: Lab = shared["lab"]
    orig = lab._run(shared["runs"]["linear"]["run_id"])
    rep = lab.reproduce_run(orig["id"], resample_seed=11)
    out = wait_done(lab, rep["run_id"])
    assert out["status"] == "succeeded", out
    assert out["replication"]["resampled"]
    new = lab._run(rep["run_id"])
    assert new["provenance"]["splits_hash"] != orig["provenance"]["splits_hash"]
    metric = lab._study(orig["study_id"])["metric"]
    # A deterministic model on new folds gives new fold scores (same folds would reproduce them).
    assert new["fold_scores"][metric] != orig["fold_scores"][metric]
    assert lab.diagnose(rep["run_id"], "folds")["fold_scores"]
    with pytest.raises(IntegrityError, match="different CV splits"):
        lab.compare_runs(rep["run_id"], orig["id"])
