"""Holdout lineage, repeated entities, withdrawal, code audit, model export, and study audit."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_lab, succeeded, wait_done
from hypotrek import audit, datasets
from hypotrek.errors import BudgetExceededError, HypoTrekError, IntegrityError
from hypotrek.lab import Lab

CUSTOM_CLASS_MODEL = """
import numpy as np
from sklearn.linear_model import LogisticRegression


class Shrunk:
    def __init__(self, C):
        self.inner = LogisticRegression(C=C, max_iter=1000)

    def fit(self, X, y):
        self.inner.fit(X.fillna(0), y)
        self.classes_ = self.inner.classes_
        return self

    def predict_proba(self, X):
        return self.inner.predict_proba(X.fillna(0))

    def predict(self, X):
        return self.inner.predict(X.fillna(0))


def build_model(params, schema):
    return Shrunk(params.get("C", 1.0))
"""

FILE_READING_MODEL = """
import pandas as pd
from sklearn.dummy import DummyClassifier

def build_model(params, schema):
    try:
        pd.read_csv("somewhere.csv")
    except Exception:
        pass
    return DummyClassifier()
"""


def grouped_frame(n_entities: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_entities):
        age, weight, effect = rng.integers(20, 80), rng.normal(70, 10), rng.normal(0, 2)
        for _ in range(rng.integers(4, 9)):
            dose = rng.choice([0, 10, 20])
            logit = effect + 0.05 * dose - 1
            rows.append(
                {
                    "entity": f"E{e:03d}",
                    "age": int(age),
                    "weight": float(weight),
                    "dose": int(dose),
                    "y": int(rng.random() < 1 / (1 + np.exp(-logit))),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fast checks without experiment processes
# ---------------------------------------------------------------------------
def test_entity_columns_detects_repeated_measurements() -> None:
    df = grouped_frame()
    found = datasets.entity_columns(df, "y")
    assert found and found[0]["column"] == "entity"
    assert {"age", "weight"} <= set(found[0]["entity_level_columns"])
    flat = pd.DataFrame({"a": np.arange(300), "b": np.random.default_rng(0).random(300), "y": [0, 1] * 150})
    assert datasets.entity_columns(flat, "y") == []


def test_registration_warns_about_repeated_entities(tmp_path: Path, offline_lab: Lab) -> None:
    path = tmp_path / "grouped.csv"
    grouped_frame().to_csv(path, index=False)
    reg = offline_lab.register_dataset("grouped", str(path), target="y", folds=3, repeats=1)
    assert any(w["type"] == "repeated_entities" and w["column"] == "entity" for w in reg["warnings"])
    reg2 = offline_lab.register_dataset(
        "grouped_by_entity", str(path), target="y", folds=3, repeats=1, group_column="entity"
    )
    assert not any(w["type"] == "repeated_entities" for w in reg2["warnings"])


def test_reregistering_the_same_rows_is_detected(offline_lab: Lab) -> None:
    a = offline_lab.register_dataset("bc_a", "sklearn:breast_cancer", folds=3, repeats=1, seed=1)
    b = offline_lab.register_dataset("bc_b", "sklearn:breast_cancer", folds=3, repeats=1, seed=2)
    warn = [w for w in b["warnings"] if w["type"] == "overlaps_registered_data"]
    assert warn and warn[0]["severity"] == "high"
    ds_a = offline_lab._dataset(a["dataset_id"])
    ds_b = offline_lab._dataset(b["dataset_id"])
    assert ds_b["lineage"] == a["dataset_id"]
    assert ds_a["exposures"] and ds_a["exposures"][0]["holdout_rows_visible_elsewhere"] > 0
    assert set(offline_lab._lineage_datasets(ds_a)) == {a["dataset_id"], b["dataset_id"]}
    c = offline_lab.register_dataset("wine", "sklearn:wine", folds=3, repeats=1)
    assert offline_lab._dataset(c["dataset_id"])["lineage"] is None


def test_withdraw_hypothesis(offline_lab: Lab) -> None:
    reg = offline_lab.register_dataset("bc", "sklearn:breast_cancer", folds=3, repeats=1)
    sid = offline_lab.create_study("t", "o", reg["dataset_id"])["study_id"]
    hid = offline_lab.propose_hypothesis(sid, "Scaling the inputs improves the linear model", "r")[
        "hypothesis_id"
    ]
    with pytest.raises(HypoTrekError):
        offline_lab.withdraw_hypothesis(hid, "short")
    out = offline_lab.withdraw_hypothesis(hid, "The experiment needs a library that is not installed.")
    assert out["status"] == "withdrawn"
    with pytest.raises(IntegrityError):
        offline_lab.withdraw_hypothesis(hid, "The experiment needs a library that is not installed.")
    with pytest.raises(IntegrityError):
        offline_lab.run_experiment(sid, "x", model="linear", hypothesis_id=hid)
    with pytest.raises(IntegrityError):
        offline_lab.conclude_hypothesis(hid, "run_a", "run_b", "n/a")
    assert offline_lab.list_hypotheses(sid, "withdrawn")[0]["hypothesis_id"] == hid
    assert "withdrawn" in offline_lab.report(sid)["markdown"].lower()


def test_code_audit_flags_file_access(offline_lab: Lab) -> None:
    flags = audit.scan_code(FILE_READING_MODEL)
    assert any(f["concern"] == "reads files" for f in flags)
    assert audit.scan_code(CUSTOM_CLASS_MODEL) == []
    reg = offline_lab.register_dataset("bc", "sklearn:breast_cancer", folds=3, repeats=1)
    sid = offline_lab.create_study("t", "o", reg["dataset_id"])["study_id"]
    out = offline_lab.run_experiment(sid, "reader", code=FILE_READING_MODEL)
    assert any("Code audit" in n for n in out["notes"])
    assert offline_lab._run(out["run_id"])["spec"]["code_audit"]


def test_old_labs_are_migrated(tmp_path: Path) -> None:
    lab = make_lab(tmp_path / "lab")
    con = sqlite3.connect(lab.paths.db)
    try:
        con.execute("ALTER TABLE datasets DROP COLUMN lineage")
        con.execute("ALTER TABLE holdout_evals DROP COLUMN notes")
        con.commit()
    except sqlite3.OperationalError:
        pytest.skip("SQLite too old for DROP COLUMN")
    finally:
        con.close()
    lab2 = Lab.open(lab.root)
    con = sqlite3.connect(lab2.paths.db)
    cols = {r[1] for r in con.execute("PRAGMA table_info(datasets)")}
    con.close()
    assert "lineage" in cols


# ---------------------------------------------------------------------------
# Real experiment processes
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_holdout_budget_is_shared_across_studies_and_reregistrations(lab: Lab) -> None:
    a = lab.register_dataset("bc_a", "sklearn:breast_cancer", folds=3, repeats=1)
    s1 = lab.create_study("one", "o", a["dataset_id"], budget={"max_holdout_evaluations": 1})["study_id"]
    s2 = lab.create_study("two", "o", a["dataset_id"], budget={"max_holdout_evaluations": 1})["study_id"]
    r1 = lab.run_experiment(s1, "lin", model="linear")["run_id"]
    r2 = lab.run_experiment(s2, "lin", model="linear", params={"C": 0.5})["run_id"]
    succeeded(lab, r1)
    succeeded(lab, r2)
    he = lab.holdout_evaluate(r1, "Final candidate chosen by cross-validation in study one.")
    succeeded(lab, he["holdout_eval_id"])
    with pytest.raises(BudgetExceededError):
        lab.holdout_evaluate(r2, "A second study on the same data should not get a fresh holdout.")
    b = lab.register_dataset("bc_b", "sklearn:breast_cancer", folds=3, repeats=1, seed=7)
    s3 = lab.create_study("three", "o", b["dataset_id"], budget={"max_holdout_evaluations": 1})["study_id"]
    r3 = lab.run_experiment(s3, "lin", model="linear")["run_id"]
    succeeded(lab, r3)
    with pytest.raises(BudgetExceededError):
        lab.holdout_evaluate(r3, "Re-registering the same rows should not reset the holdout budget.")
    usage = lab.study_status(s3)["budget"]["holdout_evaluations"]
    assert usage["used"] == 1 and usage["used_by_this_study"] == 0


@pytest.mark.slow
def test_export_predict_and_audit(lab: Lab, tmp_path: Path) -> None:
    reg = lab.register_dataset("bc", "sklearn:breast_cancer", folds=3, repeats=1)
    sid = lab.create_study("t", "o", reg["dataset_id"])["study_id"]
    runs = [
        lab.run_experiment(sid, "dummy", model="dummy", role="baseline")["run_id"],
        lab.run_experiment(sid, "linear", model="linear", role="baseline")["run_id"],
        lab.run_experiment(sid, "custom", code=CUSTOM_CLASS_MODEL, params={"C": 0.3})["run_id"],
    ]
    for r in runs:
        assert wait_done(lab, r)["status"] == "succeeded"

    for run_id, include in ((runs[1], True), (runs[2], False)):
        m = lab.export_model(run_id, include_holdout=include, wait_seconds=0)
        out = wait_done(lab, m["model_id"])
        assert out["status"] == "succeeded", out
        expected_rows = reg["rows"]["development"] + (reg["rows"]["sealed_holdout"] if include else 0)
        assert out["training_rows"] == expected_rows
        X, _ = __import__("sklearn.datasets", fromlist=["x"]).load_breast_cancer(
            return_X_y=True, as_frame=True
        )
        src = tmp_path / "new.csv"
        X.head(40).to_csv(src, index=False)
        res = lab.predict(m["model_id"], str(src), str(tmp_path / f"pred_{run_id}.csv"))
        pred = pd.read_csv(res["output"])
        assert len(pred) == 40
        proba = pred.filter(like="proba_").to_numpy()
        assert proba.shape == (40, 2) and np.allclose(proba.sum(axis=1), 1.0)
        again = lab.export_model(run_id, include_holdout=include)
        assert again["model_id"] == m["model_id"]

    with pytest.raises(HypoTrekError):
        lab.predict(m["model_id"], pd.DataFrame({"x": [1.0]}))

    result = lab.audit(sid)
    sb = result["selection_bias"]
    assert sb["available"] and sb["runs_considered"] == 3
    assert 0.5 < sb["selection_corrected_score"] <= 1.0
    assert lab.verify()["ok"]
    assert "Audit of conclusions" in lab.report(sid)["markdown"]


def test_adversarial_dataset_is_flagged(offline_lab: Lab, tmp_path: Path) -> None:
    """Near-duplicate rows, an unsplit date column, repeated entities and a post-outcome column."""
    rng = np.random.default_rng(3)
    rows = []
    for e in range(100):
        age, weight, effect = int(rng.integers(20, 80)), rng.normal(70, 10), rng.normal(0, 2)
        for _ in range(4):
            marker = rng.normal()
            y = int(rng.random() < 1 / (1 + np.exp(-(effect + marker))))
            rows.append({"entity": f"E{e:03d}", "age": age, "weight": weight, "marker": marker, "y": y})
    base = pd.DataFrame(rows)
    days = pd.to_timedelta(rng.integers(0, 365, len(base)), unit="D")
    base["visit_date"] = (pd.Timestamp("2024-01-01") + days).strftime("%Y-%m-%d")
    base["followup_flag"] = np.where(rng.random(len(base)) < 0.95, base["y"], 1 - base["y"])
    twin = base.copy()  # every visit recorded twice, the second time with a rounding difference
    twin["marker"] *= 1 + rng.normal(0, 1e-7, size=len(twin))
    df = pd.concat([base, twin], ignore_index=True)
    src = tmp_path / "adv.csv"
    df.to_csv(src, index=False)
    reg = offline_lab.register_dataset("adv", str(src), target="y", folds=3, repeats=1)
    types = {w["type"] for w in reg["warnings"]}
    assert "duplicate_feature_rows" in types, reg["warnings"]
    assert "time_column_not_set" in types
    assert "repeated_entities" in types
    leaks = [w for w in reg["warnings"] if w["type"] == "possible_target_leakage"]
    assert any(w["column"] == "followup_flag" for w in leaks)


MEMORY_HOG_MODEL = """
import numpy as np
from sklearn.dummy import DummyClassifier


class Hog(DummyClassifier):
    def fit(self, X, y):
        self.blob = np.ones((40, 1024, 1024))  # about 320 MB
        import time; time.sleep(3)
        return super().fit(X, y)


def build_model(params, schema):
    return Hog()
"""


def test_memory_limit_helpers() -> None:
    import os

    from hypotrek import limits

    assert (limits.total_memory_bytes() or 0) > 2**28
    rss = limits.rss_bytes(os.getpid())
    assert rss is not None and rss > 2**20
    assert limits.default_memory_limit_mb(4) >= 1024


@pytest.mark.slow
def test_run_over_memory_limit_is_stopped(lab: Lab) -> None:
    lab.config["settings"]["memory_limit_mb"] = 200
    lab.paths.config.write_text(__import__("json").dumps(lab.config), encoding="utf-8")
    reg = lab.register_dataset("bc", "sklearn:breast_cancer", folds=2, repeats=1)
    sid = lab.create_study("mem", "o", reg["dataset_id"])["study_id"]
    out = wait_done(lab, lab.run_experiment(sid, "hog", code=MEMORY_HOG_MODEL)["run_id"])
    assert out["status"] == "failed"
    assert "memory" in out["error"]


CLOSURE_MODEL = """
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def build_model(params, schema):
    cols = schema["numeric"][:5]

    def first_columns(X):  # a nested function: the fitted pipeline cannot be pickled
        return X[cols].fillna(0)

    return make_pipeline(FunctionTransformer(first_columns), StandardScaler(), LogisticRegression())
"""


@pytest.mark.slow
def test_unpicklable_model_is_refitted_at_prediction(lab: Lab, tmp_path: Path) -> None:
    reg = lab.register_dataset("bc", "sklearn:breast_cancer", folds=2, repeats=1)
    sid = lab.create_study("closure", "o", reg["dataset_id"])["study_id"]
    run = wait_done(lab, lab.run_experiment(sid, "closure", code=CLOSURE_MODEL)["run_id"])
    assert run["status"] == "succeeded", run
    m = wait_done(lab, lab.export_model(run["run_id"], wait_seconds=0)["model_id"])
    assert m["status"] == "succeeded", m
    assert "refitted" in m["refit_on_predict"]
    X, _ = __import__("sklearn.datasets", fromlist=["x"]).load_breast_cancer(return_X_y=True, as_frame=True)
    first = pd.read_csv(lab.predict(m["model_id"], X.head(30), str(tmp_path / "a.csv"))["output"])
    again = pd.read_csv(lab.predict(m["model_id"], X.head(30), str(tmp_path / "b.csv"))["output"])
    assert np.allclose(first.filter(like="proba_"), again.filter(like="proba_"))
    assert lab.verify()["ok"]
