"""Audits of experiment code and of a study's conclusions.

* :func:`scan_code` statically flags agent-written model code that reads files, opens network
  connections, starts processes, or executes dynamic code. It is a safeguard that makes such
  behaviour visible in the record, not a security boundary: Python can always be obfuscated. For
  enforced isolation use the container backend (``docs/scientific-integrity.md``).
* :func:`selection_bias` estimates how optimistic the best cross-validation score of a study is
  after choosing it among many runs (bootstrap bias-corrected CV, Tsamardinos et al. 2018).
* :func:`study_audit` checks whether a study's recorded conclusions are proportional to the
  evidence behind them.
"""

from __future__ import annotations

import ast
from typing import Any

import numpy as np

from hypotrek.lab import datasets, metrics, stats

_MODULE_FLAGS = {
    "subprocess": "starts processes",
    "multiprocessing": "starts processes",
    "socket": "opens network connections",
    "requests": "opens network connections",
    "urllib": "opens network connections",
    "http": "opens network connections",
    "httpx": "opens network connections",
    "ftplib": "opens network connections",
    "ctypes": "calls native code",
    "glob": "lists files",
    "shutil": "copies or deletes files",
    "sqlite3": "opens databases",
}
_CALL_FLAGS = {
    "open": "reads or writes files",
    "exec": "executes dynamic code",
    "eval": "executes dynamic code",
    "compile": "executes dynamic code",
    "__import__": "imports modules dynamically",
}
_ATTR_FLAGS = {
    "read_csv": "reads files",
    "read_parquet": "reads files",
    "read_table": "reads files",
    "read_excel": "reads files",
    "read_json": "reads files",
    "read_pickle": "reads files",
    "read_feather": "reads files",
    "read_sql": "reads databases",
    "read_text": "reads files",
    "read_bytes": "reads files",
    "loadtxt": "reads files",
    "genfromtxt": "reads files",
    "fromfile": "reads files",
    "listdir": "lists files",
    "scandir": "lists files",
    "walk": "lists files",
    "iterdir": "lists files",
    "rglob": "lists files",
    "system": "starts processes",
    "popen": "starts processes",
    "environ": "reads environment variables",
    "getenv": "reads environment variables",
    "urlopen": "opens network connections",
    "urlretrieve": "opens network connections",
}


def scan_code(code: str) -> list[dict[str, Any]]:
    """Return one entry per suspicious construct: ``{"line", "construct", "concern"}``."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    found: list[dict[str, Any]] = []
    seen: set[tuple[int, str]] = set()

    def add(node: ast.AST, construct: str, concern: str) -> None:
        key = (getattr(node, "lineno", 0), construct)
        if key not in seen:
            seen.add(key)
            found.append({"line": key[0], "construct": construct, "concern": concern})

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root in _MODULE_FLAGS:
                    add(node, f"import {a.name}", _MODULE_FLAGS[root])
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _MODULE_FLAGS:
                add(node, f"from {node.module} import ...", _MODULE_FLAGS[root])
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and f.id in _CALL_FLAGS:
                add(node, f"{f.id}(...)", _CALL_FLAGS[f.id])
            elif isinstance(f, ast.Attribute) and f.attr in _ATTR_FLAGS:
                add(node, f".{f.attr}(...)", _ATTR_FLAGS[f.attr])
            elif isinstance(f, ast.Attribute) and f.attr == "load":
                base = f.value.id if isinstance(f.value, ast.Name) else ""
                if base in ("pickle", "joblib", "np", "numpy", "torch", "dill", "cloudpickle"):
                    add(node, f"{base}.load(...)", "reads files")
        elif isinstance(node, ast.Attribute) and node.attr == "environ":
            add(node, ".environ", "reads environment variables")
    found.sort(key=lambda d: d["line"])
    return found


# ---------------------------------------------------------------------------
# Selection bias of the best cross-validation score
# ---------------------------------------------------------------------------
def _pooled_oof(lab: Any, run: dict[str, Any], ds: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    path = lab.paths.run_dir(run["id"]) / "predictions.npz"
    if not path.exists():
        return None
    pairs, repeat_ids = datasets.load_splits(lab.paths.splits(ds["id"]))
    idx, preds = [], []
    with np.load(path, allow_pickle=False) as z:
        for i, (_, va) in enumerate(pairs):
            if repeat_ids[i] == 0 and f"pred_{i}" in z:
                idx.append(va)
                preds.append(z[f"pred_{i}"])
    if not idx:
        return None
    return np.concatenate(idx), np.concatenate(preds)


def selection_bias(
    lab: Any, study: dict[str, Any], max_runs: int = 40, n_boot: int = 200, seed: int = 0
) -> dict[str, Any]:
    """Bootstrap bias-corrected estimate of the best run's score (BBC-CV).

    The best CV score in a study is the maximum over many noisy estimates, so it is optimistic.
    BBC-CV resamples the development rows with replacement, picks the best run on each bootstrap
    sample using pooled out-of-fold predictions, and scores that pick on the rows left out of the
    sample. The mean of those out-of-sample scores estimates the performance of "the best run,
    chosen this way" without needing more data. Runs that use columns flagged as possible leakage
    are excluded when at least two other runs exist.
    """
    ds = lab._dataset(study["dataset_id"])
    metric = study["metric"]
    hib = metrics.higher_is_better(metric)
    flagged = lab._flagged_columns(study["id"])
    runs = lab.ledger.query("SELECT * FROM runs WHERE study_id = ? AND status = 'succeeded'", (study["id"],))
    runs = [r for r in runs if r["metrics"] and r["metrics"].get(metric, {}).get("mean") is not None]
    # Runs on resampled folds (replications) are not comparable fold by fold with the others.
    runs = [r for r in runs if r["spec"].get("resample_seed") is None]
    # Runs using columns flagged as possible leakage are left out when there are clean alternatives,
    # matching the leaderboard, which ranks them last.
    clean = [r for r in runs if not (flagged & set(r["spec"]["resolved_features"]["all"]))]
    if len(clean) >= 2:
        runs = clean
    if len(runs) < 2:
        return {"available": False, "reason": "Needs at least two succeeded runs."}
    sign = 1.0 if hib else -1.0
    runs.sort(key=lambda r: -sign * r["metrics"][metric]["mean"])
    runs = runs[:max_runs]
    dev = lab.load_dev(ds["id"])
    y_all = dev[ds["target"]]
    if datasets.is_classification(ds["task"]):
        mapping = {c: i for i, c in enumerate(ds["classes"])}
        y_all = y_all.astype(str).map(mapping).to_numpy(dtype=np.int64)
    else:
        y_all = y_all.to_numpy(dtype=float)
    n_classes = len(ds["classes"]) if ds["classes"] else 0

    pooled: list[np.ndarray] = []
    index: np.ndarray | None = None
    kept: list[dict[str, Any]] = []
    for r in runs:
        got = _pooled_oof(lab, r, ds)
        if got is None:
            continue
        idx, pred = got
        order = np.argsort(idx, kind="mergesort")
        idx, pred = idx[order], pred[order]
        if index is None:
            index = idx
        elif len(idx) != len(index) or not np.array_equal(idx, index):
            continue
        pooled.append(pred)
        kept.append(r)
    if index is None or len(kept) < 2:
        return {"available": False, "reason": "Stored out-of-fold predictions are missing for most runs."}
    y = y_all[index]
    n = len(y)
    rng = np.random.default_rng(seed)

    def score(rows: np.ndarray, k: int) -> float:
        return metrics.single(metric, ds["task"], y[rows], pooled[k][rows], n_classes)

    apparent = [score(np.arange(n), k) for k in range(len(kept))]
    best_apparent = int(np.argmax(sign * np.asarray(apparent)))
    oob_scores, picks = [], []
    for _ in range(n_boot):
        rows = rng.integers(0, n, n)
        out = np.setdiff1d(np.arange(n), rows, assume_unique=False)
        if len(out) < 10:
            continue
        in_scores = np.asarray([score(rows, k) for k in range(len(kept))])
        if not np.all(np.isfinite(in_scores)):
            continue
        k = int(np.argmax(sign * in_scores))
        v = score(out, k)
        if np.isfinite(v):
            oob_scores.append(v)
            picks.append(k)
    if not oob_scores:
        return {"available": False, "reason": "Bootstrap failed (too few rows)."}
    corrected = float(np.mean(oob_scores))
    best = kept[best_apparent]
    stability = float(np.mean(np.asarray(picks) == best_apparent))
    return {
        "available": True,
        "method": "bootstrap bias-corrected CV (BBC-CV) over pooled out-of-fold predictions, repeat 0",
        "runs_considered": len(kept),
        "best_run": best["id"],
        "best_run_pooled_score": float(apparent[best_apparent]),
        "best_run_cv_mean": float(best["metrics"][metric]["mean"]),
        "selection_corrected_score": corrected,
        "optimism": float(sign * (apparent[best_apparent] - corrected)),
        "interval_90": [float(np.quantile(oob_scores, 0.05)), float(np.quantile(oob_scores, 0.95))],
        "best_run_chosen_in": f"{stability:.0%} of bootstrap samples",
        "bootstrap_samples": len(oob_scores),
        "interpretation": (
            "selection_corrected_score estimates what the best-looking run will score on new data from "
            "the same distribution, after accounting for having picked it among runs_considered runs. "
            "optimism is how much the uncorrected pooled score overstates it (positive = optimistic)."
        ),
    }


# ---------------------------------------------------------------------------
# Proportionality of conclusions
# ---------------------------------------------------------------------------
def study_audit(lab: Any, study_id: str, bootstrap: bool = True) -> dict[str, Any]:
    s = lab._study(study_id)
    ds = lab._dataset(s["dataset_id"])
    metric = s["metric"]
    hyps = lab.ledger.query("SELECT * FROM hypotheses WHERE study_id = ? ORDER BY created", (study_id,))
    findings = lab.ledger.query("SELECT * FROM findings WHERE study_id = ? ORDER BY created", (study_id,))
    runs = {r["id"]: r for r in lab.ledger.query("SELECT * FROM runs WHERE study_id = ?", (study_id,))}
    holdouts = lab.ledger.query(
        "SELECT * FROM holdout_evals WHERE study_id = ? AND status = 'succeeded' ORDER BY created",
        (study_id,),
    )
    flagged = lab._flagged_columns(study_id)
    issues: list[dict[str, Any]] = []

    def issue(severity: str, kind: str, detail: str, ref: str | None = None) -> None:
        issues.append({"severity": severity, "type": kind, "detail": detail, **({"ref": ref} if ref else {})})

    tested = [h for h in hyps if h["verdict"] and "test" in h["verdict"]]
    adjusted = stats.holm_adjust([h["verdict"]["test"]["p_value"] for h in tested]) if tested else []
    adj = {h["id"]: a for h, a in zip(tested, adjusted)}
    for h in tested:
        v = h["verdict"]
        if h["status"] == "supported" and adj[h["id"]] > 0.05:
            issue(
                "medium",
                "not_significant_after_correction",
                f"Supported, but the Holm-adjusted p-value across {len(tested)} tests is {adj[h['id']]:.3g}.",
                h["id"],
            )
        if v.get("overridden"):
            issue(
                "medium",
                "verdict_overridden",
                f"Recorded '{v['verdict']}' against the statistical verdict '{v['statistical_verdict']}'.",
                h["id"],
            )
        for note in v.get("integrity_notes", []):
            issue("medium" if "Post-hoc" in note else "low", "hypothesis_integrity", note, h["id"])
        cand = runs.get(v["candidate_run"])
        if cand and flagged & set(cand["spec"]["resolved_features"]["all"]) and h["status"] == "supported":
            issue(
                "high",
                "supported_by_leaky_run",
                f"The supporting run uses columns flagged as possible leakage "
                f"{sorted(flagged & set(cand['spec']['resolved_features']['all']))}.",
                h["id"],
            )
    hyp_by_id = {h["id"]: h for h in hyps}
    for f in findings:
        ev_h = [hyp_by_id[x] for x in f["evidence"]["hypotheses"] if x in hyp_by_id]
        ev_r = [runs[x] for x in f["evidence"]["runs"] if x in runs]
        if f["confidence"] == "high" and ev_h and not any(h["status"] == "supported" for h in ev_h):
            issue(
                "medium",
                "confidence_exceeds_evidence",
                "High-confidence finding whose cited hypotheses are all "
                f"{sorted({h['status'] for h in ev_h})}.",
                f["id"],
            )
        if f["confidence"] == "high" and not ev_h:
            issue(
                "low",
                "untested_claim",
                "High-confidence finding cites runs only; no pre-registered hypothesis tested it.",
                f["id"],
            )
        leaky = [r["id"] for r in ev_r if flagged & set(r["spec"]["resolved_features"]["all"])]
        if leaky:
            issue("high", "finding_uses_leaky_runs", f"Cites runs using flagged columns: {leaky}.", f["id"])
    if len(holdouts) > 1:
        issue(
            "medium",
            "repeated_holdout_use",
            f"The holdout was evaluated {len(holdouts)} times in this study; choosing between these runs "
            "by holdout score turns it into a validation set.",
        )
    for h in holdouts:
        for note in h.get("notes") or []:
            issue("high", "holdout_exposed", note, h["id"])
        r = runs.get(h["run_id"])
        if r and r["metrics"] and h["metrics"] and h["metrics"].get(metric) is not None:
            cv = r["metrics"][metric]
            gap = h["metrics"][metric] - cv["mean"]
            if not metrics.higher_is_better(metric):
                gap = -gap
            if cv["std"] and gap < -2 * cv["std"]:
                issue(
                    "medium",
                    "holdout_below_cv",
                    f"Holdout {metric} {h['metrics'][metric]:.4f} is more than two fold-standard-deviations "
                    f"worse than CV {cv['mean']:.4f}; the CV estimate was optimistic or the data shifted.",
                    h["id"],
                )
    for w in ds["warnings"]:
        if w.get("type") == "repeated_entities":
            issue("high", "unaddressed_repeated_entities", w["detail"], ds["id"])
    code_flags = {rid: r["spec"].get("code_audit") for rid, r in runs.items() if r["spec"].get("code_audit")}
    for rid, flags in code_flags.items():
        concerns = sorted({f["concern"] for f in flags})
        issue("medium", "code_accesses_outside_inputs", f"Experiment code {', '.join(concerns)}.", rid)
    open_h = [h["id"] for h in hyps if h["status"] in ("proposed", "testing")]
    if open_h:
        issue("low", "open_hypotheses", f"{len(open_h)} hypotheses are neither concluded nor withdrawn.")

    out: dict[str, Any] = {
        "study_id": study_id,
        "primary_metric": metric,
        "hypothesis_tests": len(tested),
        "issues": issues,
        "summary": (
            f"{sum(i['severity'] == 'high' for i in issues)} high, "
            f"{sum(i['severity'] == 'medium' for i in issues)} medium, "
            f"{sum(i['severity'] == 'low' for i in issues)} low severity issues"
        ),
    }
    if bootstrap:
        out["selection_bias"] = selection_bias(lab, s)
    return out
