"""Untrusted experiment execution.

This module runs in a child process with a scrubbed environment and a temporary
working directory. It receives training rows *with* labels and evaluation rows
*without* labels, fits a fresh model per job, and writes predictions as plain
``.npy`` arrays. It never sees validation or holdout labels and never computes
or reports metrics; the trusted worker does that. Agent-written model code runs
only here.

Usage: ``python -m hypotrek.lab.sandbox <io_dir>``
"""

from __future__ import annotations

import json
import pickle
import random
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def add_derived(X: pd.DataFrame, derived: dict[str, str]) -> pd.DataFrame:
    if not derived:
        return X
    X = X.copy()
    for name, expr in derived.items():
        X[name] = pd.to_numeric(X.eval(expr, engine="python"), errors="coerce").astype(float)
    return X


def _proba(model: Any, X: pd.DataFrame, n_classes: int) -> np.ndarray:
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "steps"):
        classes = getattr(model.steps[-1][1], "classes_", None)
    if hasattr(model, "predict_proba"):
        p = np.asarray(model.predict_proba(X), dtype=float)
    else:
        hard = np.asarray(model.predict(X)).astype(int)
        cls_list = list(classes) if classes is not None else list(range(n_classes))
        p = np.zeros((len(hard), len(cls_list)))
        for j, c in enumerate(cls_list):
            p[:, j] = hard == c
    if classes is None:
        classes = np.arange(p.shape[1])
    full = np.zeros((p.shape[0], n_classes))
    for j, c in enumerate(classes):
        full[:, int(c)] = p[:, j]
    return full


def build(task_spec: dict[str, Any], numeric: list[str], categorical: list[str]) -> Any:
    from hypotrek.lab import models

    m = task_spec["model"]
    seed = task_spec["seed"]
    if m["kind"] == "declarative":
        return models.build_declarative(
            m["name"],
            m.get("params", {}),
            task_spec["task"],
            m.get("preprocessing", {}),
            numeric,
            categorical,
            seed,
        )
    module = models.load_code_module(m["path"])
    schema = {
        **task_spec["schema"],
        "numeric": numeric,
        "categorical": categorical,
        "features": numeric + categorical,
        "seed": seed,
    }
    return module.build_model(dict(m.get("params", {})), schema)


def _predict(model: Any, X: pd.DataFrame, task: str, n_classes: int) -> np.ndarray:
    if task == "regression":
        return np.asarray(model.predict(X), dtype=float).reshape(-1)
    return _proba(model, X, n_classes)


def export(io: Path, spec: dict[str, Any]) -> int:
    """Fit once on all given rows and pickle the fitted model for later prediction."""
    from hypotrek.lab import models

    derived = spec.get("derived", {})
    numeric = list(spec["numeric"]) + list(derived)
    job = spec["jobs"][0]
    model = build(spec, numeric, list(spec["categorical"]))
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(add_derived(job["X_train"], derived), job["y_train"])
    fit_s = time.perf_counter() - t0
    meta: dict[str, Any] = {"jobs": [{"fit_seconds": fit_s}]}
    try:
        blob = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    except (pickle.PicklingError, AttributeError, TypeError) as e:
        # Unpicklable models (closures, lambdas, open handles) are refitted at prediction time.
        blob = pickle.dumps(
            models.RefitOnLoad(job["X_train"], job["y_train"], f"{type(e).__name__}: {e}"),
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        meta["refit_on_predict"] = f"The fitted model could not be saved ({type(e).__name__}: {e}); "
        meta["refit_on_predict"] += "it is refitted from the stored training rows at each prediction."
    (io / "model.pkl").write_bytes(blob)
    # Predictions on the training rows let the worker check that the saved model loads and predicts.
    np.save(
        io / "pred_0.npy",
        _predict(model, add_derived(job["X_train"], derived), spec["task"], spec.get("n_classes") or 0),
        allow_pickle=False,
    )
    (io / "sandbox_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return 0


def predict_saved(io: Path, spec: dict[str, Any]) -> int:
    """Load a model saved by :func:`export` and predict new rows."""
    from hypotrek.lab import models

    if spec["model"]["kind"] == "code":
        # Classes defined in agent code are pickled by reference to their module, which
        # load_code_module registers under a fixed name.
        models.load_code_module(spec["model"]["path"])
    with open(io / "model.pkl", "rb") as f:
        model = pickle.load(f)
    derived = spec.get("derived", {})
    if isinstance(model, models.RefitOnLoad):
        stored = model
        model = build(spec, list(spec["numeric"]) + list(derived), list(spec["categorical"]))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(add_derived(stored.X, derived), stored.y)
    X = add_derived(spec["jobs"][0]["X_eval"], derived)
    np.save(
        io / "pred_0.npy", _predict(model, X, spec["task"], spec.get("n_classes") or 0), allow_pickle=False
    )
    (io / "sandbox_meta.json").write_text(json.dumps({"jobs": []}), encoding="utf-8")
    return 0


def main(io_dir: str) -> int:
    io = Path(io_dir)
    # task.pkl is written by the trusted worker for this child only. Data flows
    # back to the worker exclusively as .npy arrays loaded with allow_pickle=False,
    # so the trusted side never unpickles anything produced by untrusted code.
    with open(io / "task.pkl", "rb") as f:
        spec = pickle.load(f)
    mode = spec.get("mode", "cv")
    seed = int(spec["seed"])
    random.seed(seed)
    np.random.seed(seed % (2**32))
    if mode == "export":
        return export(io, spec)
    if mode == "predict":
        return predict_saved(io, spec)
    task = spec["task"]
    n_classes = spec.get("n_classes") or 0
    derived = spec.get("derived", {})
    numeric = list(spec["numeric"]) + list(derived)
    categorical = list(spec["categorical"])
    meta: dict[str, Any] = {"jobs": [], "warnings": []}
    seen_warnings: set[str] = set()

    for i, job in enumerate(spec["jobs"]):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            X_train = add_derived(job["X_train"], derived)
            X_eval = add_derived(job["X_eval"], derived)
            model = build(spec, numeric, categorical)
            t0 = time.perf_counter()
            model.fit(X_train, job["y_train"])
            fit_s = time.perf_counter() - t0

            def predict(X: pd.DataFrame, model: Any = model) -> np.ndarray:
                if task == "regression":
                    return np.asarray(model.predict(X), dtype=float).reshape(-1)
                return _proba(model, X, n_classes)

            t0 = time.perf_counter()
            pred = predict(X_eval)
            pred_s = time.perf_counter() - t0
            np.save(io / f"pred_{i}.npy", pred, allow_pickle=False)

            perm_cols = job.get("permute_columns") or []
            rng = np.random.default_rng(seed + 1000 + i)
            for j, col in enumerate(perm_cols):
                Xp = job["X_eval"].copy()
                Xp[col] = rng.permutation(Xp[col].to_numpy())
                np.save(io / f"pred_{i}_perm_{j}.npy", predict(add_derived(Xp, derived)), allow_pickle=False)

            n_out = None
            if hasattr(model, "steps") and hasattr(model.steps[0][1], "get_feature_names_out"):
                try:
                    n_out = len(model.steps[0][1].get_feature_names_out())
                except Exception:
                    n_out = None
            meta["jobs"].append(
                {"fit_seconds": round(fit_s, 4), "predict_seconds": round(pred_s, 4), "n_model_inputs": n_out}
            )
            for w in caught:
                msg = f"{w.category.__name__}: {str(w.message)[:200]}"
                if msg not in seen_warnings and len(seen_warnings) < 8:
                    seen_warnings.add(msg)
                    meta["warnings"].append(msg)

    (io / "sandbox_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1]))
    except Exception:
        traceback.print_exc()
        sys.exit(1)
