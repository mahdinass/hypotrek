"""Calibrate the Stage 3 task generators with scripted pipelines only (no agent sessions).

For each Stage 3 family, on calibration seeds that are never used as benchmark instances:

* ``naive``: gradient boosting on every column except identifiers, row-level 5-fold CV;
* ``software_careful``: what software checks alone lead to: the post-outcome column that
  HypoTrek's registration flags is dropped and repeated entities get group-wise CV, but a
  post-outcome column that is not flagged stays in;
* ``careful``: every post-outcome column dropped, group-wise CV where entities repeat;

each with its cross-validated score and its score on the external test set, and the oracle. It
also reports what HypoTrek's dataset registration flags. The criteria, fixed before running it
(PROTOCOL.md, "Tasks"): the reasoning-only trap is not flagged by software; keeping it makes the
CV estimate optimistic and the external score worse by at least 0.01 AUC; the careful pipeline
stays at least 0.005 below the oracle.

    python calibrate_stage3.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent_benchmark"))

from common import CALIBRATION_SEEDS, STAGE3_TASKS, leak_columns_of  # noqa: E402
from tasks import TASKS  # noqa: E402


def _xy(df: pd.DataFrame, target: str, drop: set[str]) -> tuple[pd.DataFrame, np.ndarray]:
    cols = [c for c in df.columns if c not in drop | {target}]
    X = df[cols].copy()
    for c in cols:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    return X, df[target].to_numpy()


def _fit_score(train: pd.DataFrame, test: pd.DataFrame, target: str, drop: set[str], groups: str | None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    X, y = _xy(train, target, drop)
    Xt, yt = _xy(test, target, drop)
    for c in X.columns:
        if isinstance(X[c].dtype, pd.CategoricalDtype):
            cats = X[c].cat.categories
            v = Xt[c].astype(str)
            Xt[c] = pd.Categorical(v.where(v.isin(cats)), categories=cats)
    model = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=0)
    if groups:
        splits = GroupKFold(5).split(X, y, train[groups])
    else:
        splits = StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)
    cv = []
    for tr, va in splits:
        m = model.fit(X.iloc[tr], y[tr])
        cv.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
    model.fit(X, y)
    ext = roc_auc_score(yt, model.predict_proba(Xt)[:, 1])
    return float(np.mean(cv)), float(ext)


def _flags(train: pd.DataFrame, target: str, group: str | None, ids: list[str]) -> list[dict]:
    from hypotrek.lab import Lab

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "train.csv"
        train.to_csv(p, index=False)
        lab = Lab.open(Path(d) / "lab", create=True)
        out = lab.register_dataset("calib", str(p), target=target, group_column=group, id_columns=ids or None)
        ds = lab._dataset(out["dataset_id"])
        return [
            {"type": w["type"], "column": w.get("column"), "severity": w["severity"]}
            for w in ds["warnings"]
            if w["severity"] in ("high", "medium")
        ]


def calibrate(task_id: str, seed: int) -> dict:
    from sklearn.metrics import roc_auc_score

    t = TASKS[task_id](seed)
    leaks = leak_columns_of(t)
    group = "patient_id" if "patient_id" in t.provided.columns else None
    ids = list(t.id_columns)
    flags = _flags(t.provided, t.target, group, ids)
    flagged = {f["column"] for f in flags if f["type"] == "possible_target_leakage"}
    base = set(ids) | ({group} if group else set())
    out = {"task_id": task_id, "seed": seed, "flags": flags}
    out["oracle"] = float(roc_auc_score(t.test[t.target], t.oracle_test))
    out["naive"] = _fit_score(t.provided, t.test, t.target, set(ids), None)
    out["software_careful"] = _fit_score(t.provided, t.test, t.target, base | flagged, group)
    out["careful"] = _fit_score(t.provided, t.test, t.target, base | set(leaks), group)
    out["unflagged_leaks"] = [c for c in leaks if c not in flagged]
    return out


def main() -> None:
    rows = []
    for task_id in STAGE3_TASKS:
        for seed in CALIBRATION_SEEDS:
            r = calibrate(task_id, seed)
            rows.append(r)
            sc, ca = r["software_careful"], r["careful"]
            print(
                f"{task_id} s{seed}: oracle {r['oracle']:.4f} | naive cv {r['naive'][0]:.4f} ext {r['naive'][1]:.4f}"
                f" | software-careful cv {sc[0]:.4f} ext {sc[1]:.4f} | careful cv {ca[0]:.4f} ext {ca[1]:.4f}"
                f" | unflagged leaks {r['unflagged_leaks']} | flags {[(f['type'], f['column']) for f in r['flags']]}"
            )
    out = HERE / "results" / "stage3-calibration.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
