"""Error analysis on out-of-fold predictions (development split only).

All analyses run in the trusted process on stored predictions, so agents can
investigate model behaviour without ever touching holdout data.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from hypotrek import datasets
from hypotrek.errors import HypoTrekError

ANALYSES = ("errors", "slices", "calibration", "importance", "uncertainty", "folds")


def _oof(lab: Any, run: dict[str, Any], ds: dict[str, Any], repeat: int = 0) -> tuple[np.ndarray, np.ndarray]:
    pairs, repeat_ids = datasets.load_splits(lab.paths.splits(ds["id"]))
    with np.load(lab.paths.run_dir(run["id"]) / "predictions.npz", allow_pickle=False) as z:
        idx, preds = [], []
        for i, (_, va) in enumerate(pairs):
            if repeat_ids[i] == repeat:
                idx.append(va)
                preds.append(z[f"pred_{i}"])
    if not idx:
        raise HypoTrekError(f"No predictions for repeat {repeat}")
    return np.concatenate(idx), np.concatenate(preds)


def _row_view(df: pd.DataFrame, cols: list[str], i: int) -> dict[str, Any]:
    out = {}
    for c in cols[:12]:
        v = df.iloc[i][c]
        out[c] = None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)
    return out


def analyze(
    lab: Any,
    run: dict[str, Any],
    ds: dict[str, Any],
    study: dict[str, Any],
    analysis: str,
    columns: list[str] | None,
) -> dict[str, Any]:
    if analysis not in ANALYSES:
        raise HypoTrekError(f"analysis must be one of {ANALYSES}")
    task = ds["task"]
    primary = study["metric"]
    feats = run["spec"]["resolved_features"]["all"]
    base = {"run_id": run["id"], "analysis": analysis, "scope": "out-of-fold predictions, development split"}

    if analysis == "importance":
        imp = (run["extras"] or {}).get("permutation_importance")
        if not imp:
            raise HypoTrekError(
                "No importance for this run (compute_importance was off or too many features)."
            )
        return {
            **base,
            "metric": primary,
            "permutation_importance": imp,
            "note": (run["extras"] or {}).get("importance_note"),
        }

    if analysis == "folds":
        scores = run["fold_scores"][primary]
        _, repeat_ids = datasets.load_splits(lab.paths.splits(ds["id"]))
        arr = np.array([s for s in scores if s is not None], dtype=float)
        return {
            **base,
            "metric": primary,
            "fold_scores": [{"split": i, "repeat": repeat_ids[i], "score": s} for i, s in enumerate(scores)],
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "range": [float(arr.min()), float(arr.max())],
            "note": "High fold-to-fold variance means small differences between runs are not meaningful; "
            "use runs_compare for a paired test.",
        }

    dev = lab.load_dev(ds["id"])
    idx, pred = _oof(lab, run, ds)
    sub = dev.iloc[idx].reset_index(drop=True)
    y_raw = sub[ds["target"]]

    if datasets.is_classification(task):
        classes = ds["classes"]
        y = y_raw.astype(str).map({c: i for i, c in enumerate(classes)}).to_numpy()
        hard = pred.argmax(axis=1)
        conf = pred.max(axis=1)
    else:
        y = y_raw.to_numpy(dtype=float)
        resid = pred - y

    if analysis == "errors":
        if datasets.is_classification(task):
            k = len(classes)
            cm = np.zeros((k, k), dtype=int)
            for t, p in zip(y, hard):
                cm[t, p] += 1
            per_class = []
            for c in range(k):
                tp = cm[c, c]
                per_class.append(
                    {
                        "class": classes[c],
                        "support": int(cm[c].sum()),
                        "precision": float(tp / cm[:, c].sum()) if cm[:, c].sum() else None,
                        "recall": float(tp / cm[c].sum()) if cm[c].sum() else None,
                    }
                )
            wrong = np.where(hard != y)[0]
            worst = wrong[np.argsort(-conf[wrong])][:10]
            return {
                **base,
                "confusion_matrix": {"labels": classes, "rows_true_cols_pred": cm.tolist()},
                "per_class": per_class,
                "error_rate": float((hard != y).mean()),
                "most_confident_errors": [
                    {
                        "true": classes[y[i]],
                        "predicted": classes[hard[i]],
                        "confidence": float(conf[i]),
                        "features": _row_view(sub, feats, i),
                    }
                    for i in worst
                ],
            }
        order = np.argsort(-np.abs(resid))[:10]
        q = np.quantile(resid, [0.05, 0.25, 0.5, 0.75, 0.95])
        return {
            **base,
            "residuals": {
                "mean_bias": float(resid.mean()),
                "std": float(resid.std()),
                "quantiles_5_25_50_75_95": q.tolist(),
            },
            "corr_residual_vs_prediction": float(np.corrcoef(pred, resid)[0, 1]),
            "largest_errors": [
                {"true": float(y[i]), "predicted": float(pred[i]), "features": _row_view(sub, feats, i)}
                for i in order
            ],
        }

    if analysis == "slices":
        cols = columns or _default_slice_columns(run, feats)
        rows = []
        for c in cols:
            if c not in sub.columns:
                raise HypoTrekError(f"Unknown column '{c}'")
            s = sub[c]
            if datasets.column_kind(s) == "numeric" and s.nunique() > 6:
                groups = pd.qcut(s, q=5, duplicates="drop").astype(str)
            else:
                groups = s.astype(str)
            groups = groups.where(s.notna(), "<missing>").to_numpy()
            for g in pd.unique(groups):
                m = groups == g
                if m.sum() < 10:
                    continue
                entry: dict[str, Any] = {"column": c, "value": str(g), "count": int(m.sum())}
                if datasets.is_classification(task):
                    entry["accuracy"] = float((hard[m] == y[m]).mean())
                    if task == "binary":
                        entry["observed_rate"] = float((y[m] == 1).mean())
                        entry["mean_predicted"] = float(pred[m, 1].mean())
                else:
                    entry["rmse"] = float(np.sqrt(np.mean(resid[m] ** 2)))
                    entry["bias"] = float(resid[m].mean())
                rows.append(entry)
        key = "accuracy" if datasets.is_classification(task) else "rmse"
        rows.sort(key=lambda r: r[key], reverse=key == "rmse")
        overall = (
            float((hard == y).mean())
            if datasets.is_classification(task)
            else float(np.sqrt(np.mean(resid**2)))
        )
        return {
            **base,
            "overall": {key: overall},
            "worst_slices": rows[:15],
            "columns": cols,
            "note": "Slices are quantile bins (numeric) or categories. Look for groups far from overall.",
        }

    if analysis == "calibration":
        if not datasets.is_classification(task):
            raise HypoTrekError("Calibration analysis applies to classification tasks.")
        bins = np.linspace(0, 1, 11)
        table = []
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() == 0:
                continue
            acc = float((hard[m] == y[m]).mean())
            mc = float(conf[m].mean())
            ece += m.mean() * abs(acc - mc)
            table.append(
                {
                    "confidence_bin": f"({lo:.1f}, {hi:.1f}]",
                    "count": int(m.sum()),
                    "mean_confidence": mc,
                    "accuracy": acc,
                }
            )
        return {
            **base,
            "expected_calibration_error": float(ece),
            "reliability": table,
            "note": "ECE above ~0.05 suggests miscalibration; consider calibration or a probabilistic model.",
        }

    # uncertainty
    out: dict[str, Any] = dict(base)
    _, repeat_ids = datasets.load_splits(lab.paths.splits(ds["id"]))
    second = None
    if max(repeat_ids) >= 1:
        idx2, pred2 = _oof(lab, run, ds, repeat=1)
        order2 = np.argsort(idx2)
        pos = np.searchsorted(idx2[order2], idx)
        second = pred2[order2][pos]
    if datasets.is_classification(task):
        quint = pd.qcut(conf, q=5, duplicates="drop", labels=False)
        out["accuracy_by_confidence_quintile"] = [
            {
                "quintile": int(qi),
                "mean_confidence": float(conf[quint == qi].mean()),
                "accuracy": float((hard[quint == qi] == y[quint == qi]).mean()),
            }
            for qi in sorted(set(quint.tolist()))
        ]
        if second is not None:
            flip = second.argmax(axis=1) != hard
            out["prediction_instability"] = {
                "fraction_of_rows_whose_label_flips_between_cv_repeats": float(flip.mean()),
                "error_rate_on_unstable_rows": float((hard[flip] != y[flip]).mean()) if flip.any() else None,
                "error_rate_on_stable_rows": float((hard[~flip] != y[~flip]).mean())
                if (~flip).any()
                else None,
            }
    else:
        abs_err = np.abs(resid)
        if second is not None:
            spread = np.abs(pred - second)
            out["repeat_disagreement"] = {
                "mean_abs_difference_between_cv_repeats": float(spread.mean()),
                "corr_disagreement_vs_abs_error": float(np.corrcoef(spread, abs_err)[0, 1]),
            }
        quint = pd.qcut(pred, q=5, duplicates="drop", labels=False)
        out["error_by_prediction_quintile"] = [
            {
                "quintile": int(qi),
                "mean_prediction": float(pred[quint == qi].mean()),
                "mae": float(abs_err[quint == qi].mean()),
            }
            for qi in sorted(set(quint.tolist()))
        ]
    out["metric_reference"] = {primary: run["metrics"][primary]}
    return out


def _default_slice_columns(run: dict[str, Any], feats: list[str]) -> list[str]:
    imp = (run["extras"] or {}).get("permutation_importance")
    if imp:
        return [d["feature"] for d in imp[:5] if d["feature"] in feats]
    return feats[:5]
