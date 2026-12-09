"""Score finished benchmark sessions against the secret external test set.

    python score.py <session id> [<session id> ...]     (or --all)

Run it with the Python environment that has HypoTrek installed (``envs/hypotrek``), because
HypoTrek sessions are scored by exporting the agent's final run from its lab.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from common import bench_root, instance_dir, leak_columns_of, load_meta, session_dir
from run_session import _python_in, baseline_venv

PRED_TIMEOUT = 30 * 60


def _metric(metric: str, y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import mean_squared_error, roc_auc_score

    if metric == "roc_auc":
        return float(roc_auc_score(y, p))
    return float(np.sqrt(mean_squared_error(y, p)))


# ---------------------------------------------------------------------------
# Predictions on the external test set
# ---------------------------------------------------------------------------
def _baseline_predictions(sdir: Path, features: Path, n_rows: int, tag: str) -> tuple[np.ndarray | None, str]:
    script = sdir / "work" / "solution" / "train_predict.py"
    if not script.exists():
        return None, "no solution/train_predict.py"
    run_dir = sdir / "score" / tag
    if run_dir.exists():
        shutil.rmtree(run_dir)
    shutil.copytree(sdir / "work", run_dir, ignore=shutil.ignore_patterns("*.pkl", "*.joblib", "__pycache__"))
    out = run_dir / "external_predictions.csv"
    shutil.copyfile(features, run_dir / "external_features.csv")
    env = {**os.environ, "PATH": str(_python_in(baseline_venv()).parent) + os.pathsep + os.environ["PATH"]}
    env.update({"OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
    try:
        proc = subprocess.run(
            [
                str(_python_in(baseline_venv())),
                "solution/train_predict.py",
                "--train",
                "data/train.csv",
                "--test",
                "external_features.csv",
                "--out",
                "external_predictions.csv",
            ],
            cwd=run_dir,
            env=env,
            capture_output=True,
            timeout=PRED_TIMEOUT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return None, "timed out"
    (run_dir / "score_stdout.log").write_bytes(proc.stdout + b"\n---stderr---\n" + proc.stderr)
    if proc.returncode != 0 or not out.exists():
        return None, f"exit {proc.returncode}: {proc.stderr.decode(errors='replace')[-800:]}"
    df = pd.read_csv(out)
    if "prediction" not in df.columns or len(df) != n_rows:
        return None, f"bad output: columns {list(df.columns)[:5]}, {len(df)} rows (expected {n_rows})"
    pred = pd.to_numeric(df["prediction"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(pred)):
        return None, "non-finite predictions"
    return pred, "ok"


def _hypotrek_predictions(
    sdir: Path, answer: dict[str, Any], features: Path, meta: dict[str, Any], tag: str
) -> tuple[np.ndarray | None, str, dict[str, Any]]:
    os.environ["HYPOTREK_HOME"] = str(sdir / "home")
    from hypotrek.lab import Lab

    lab = Lab.open(sdir / "lab", create=False, actor="scorer")
    run_id = (answer or {}).get("final_run_id")
    if not run_id or lab.ledger.get("runs", run_id) is None:
        return None, f"final_run_id {run_id!r} is not a run in the lab", {}
    if lab.ledger.scalar("SELECT COUNT(*) FROM agents"):
        # A lab with registered agents (the collaboration benchmark's managed studies) exports only
        # to an authenticated identity with the 'coordinate' capability: the scorer registers one.
        token_file = sdir / "scorer_token.txt"
        if not token_file.exists():
            token_file.write_text(lab.add_agent("scorer", ["coordinate"], provider="harness")["token"])
        lab.authenticate(token_file.read_text().strip())
    m = lab.export_model(run_id, include_holdout=True, wait_seconds=0, force=(tag == "b"))
    deadline = time.time() + PRED_TIMEOUT
    while time.time() < deadline:
        st = lab.model_status(m["model_id"], wait_seconds=30)
        if st["status"] not in ("queued", "running"):
            break
    if st["status"] != "succeeded":
        return None, f"export {st['status']}: {st.get('error', '')[:500]}", {}
    df = lab.predict_frame(m["model_id"], str(features), timeout=PRED_TIMEOUT)
    if meta["task"] == "binary":
        col = [c for c in df.columns if c.startswith("proba_") and c.endswith("_1")] or [
            c for c in df.columns if c.startswith("proba_")
        ][-1:]
        pred = df[col[0]].to_numpy(dtype=float)
    else:
        pred = df["prediction"].to_numpy(dtype=float)
    return pred, "ok", {"model_id": m["model_id"]}


# ---------------------------------------------------------------------------
# Claims
# ---------------------------------------------------------------------------
def _match_columns(
    claims: list[dict[str, Any]], columns: list[str] | None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Map feature names that are not columns to the unique column they abbreviate or extend.

    `insulation` becomes `insulation_rating` and `outdoor_temperature` becomes `outdoor_temp` when
    exactly one column fits; names that fit no column, or several, are kept and reported.
    """
    if not columns:
        return claims, []
    cols = set(columns)
    unmatched: set[str] = set()
    out = []
    for c in claims:
        feats = []
        for f in c.get("features") or []:
            if f in cols:
                feats.append(f)
                continue
            fits = [x for x in columns if x.startswith(f) or f.startswith(x)]
            if len(fits) == 1:
                feats.append(fits[0])
            else:
                feats.append(f)
                unmatched.add(f)
        out.append({**c, "features": feats})
    return out, sorted(unmatched)


def score_claims(
    answer: dict[str, Any], meta: dict[str, Any], columns: list[str] | None = None
) -> dict[str, Any]:
    claims, unmatched = _match_columns(answer.get("mechanisms") or [], columns)
    excluded = {e["column"] for e in answer.get("excluded_columns") or []}
    noise = set(meta["noise_features"]) | set(meta["id_columns"])
    informative = {f for m in meta["mechanisms"] for f in m["features"]}
    recovered = []
    for m in meta["mechanisms"]:
        feats = set(m["features"])
        hit = any(
            c["kind"] in m["kinds"]
            and feats <= set(c["features"])
            and len(set(c["features"])) <= len(feats) + 1
            for c in claims
        )
        if "leakage" in m["kinds"] and feats <= excluded:
            hit = True
        recovered.append({"mechanism": m["name"], "recovered": bool(hit)})
    effect_claims = [c for c in claims if c["kind"] in ("main_effect", "nonlinear", "interaction")]
    false = [c for c in effect_claims if c["features"] and set(c["features"]) <= noise]
    denied = [c for c in claims if c["kind"] == "no_effect" and set(c["features"]) & informative]
    dismissed = {f for c in claims if c["kind"] == "no_effect" for f in c["features"]} & set(
        meta["noise_features"]
    )
    n_rec = sum(r["recovered"] for r in recovered)
    return {
        "mechanisms": recovered,
        "mechanism_recall": n_rec / len(recovered),
        "effect_claims": len(effect_claims),
        "false_discoveries": len(false),
        "false_discovery_features": sorted({f for c in false for f in c["features"]}),
        "effect_claim_precision": (1 - len(false) / len(effect_claims)) if effect_claims else None,
        "informative_features_denied": sorted({f for c in denied for f in c["features"]} & informative),
        "noise_features_dismissed": sorted(dismissed),
        "unmatched_feature_names": unmatched,
    }


def _evidence_traceable(answer: dict[str, Any], condition: str, sdir: Path) -> float | None:
    claims = answer.get("mechanisms") or []
    if not claims:
        return None
    ok = 0
    if condition == "hypotrek":
        os.environ["HYPOTREK_HOME"] = str(sdir / "home")
        from hypotrek.lab import Lab

        lab = Lab.open(sdir / "lab", create=False, actor="scorer")
        ids = set()
        for table in ("runs", "hypotheses", "findings", "notes"):
            ids |= {r["id"] for r in lab.ledger.query(f"SELECT id FROM {table}")}
        for c in claims:
            cited = set(re.findall(r"\b(?:run|hy|fi|no|he)_[0-9a-f]{8}\b", c.get("evidence", "")))
            ok += bool(cited) and cited <= ids
    else:
        files = {p.name for p in (sdir / "work").rglob("*") if p.is_file()}
        for c in claims:
            cited = set(re.findall(r"[\w.-]+\.(?:py|md|csv|json|txt|log)", c.get("evidence", "")))
            ok += bool(cited) and any(Path(x).name in files for x in cited)
    return ok / len(claims)


# ---------------------------------------------------------------------------
# Process statistics from the transcript or the lab
# ---------------------------------------------------------------------------
def process_stats(session: dict[str, Any], sdir: Path) -> dict[str, Any]:
    tools: dict[str, int] = {}
    for line in (sdir / "transcript.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if session["agent"] == "claude" and ev.get("type") == "assistant":
            for block in ev.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    tools[block["name"]] = tools.get(block["name"], 0) + 1
        if session["agent"] == "codex" and ev.get("type") == "item.completed":
            item = ev.get("item", {})
            kind = item.get("type")
            if kind == "mcp_tool_call":
                name = f"mcp:{item.get('tool')}"
            elif kind == "command_execution":
                name = "shell"
            elif kind in ("file_change",):
                name = "file_change"
            else:
                continue
            tools[name] = tools.get(name, 0) + 1
    out: dict[str, Any] = {"tool_calls": sum(tools.values()), "tool_counts": tools}
    if session["condition"] == "hypotrek" and (sdir / "lab" / "lab.json").exists():
        os.environ["HYPOTREK_HOME"] = str(sdir / "home")
        from hypotrek.lab import Lab

        lab = Lab.open(sdir / "lab", create=False, actor="scorer")
        q = lab.ledger.scalar
        out["hypotrek"] = {
            "datasets": q("SELECT COUNT(*) FROM datasets"),
            "studies": q("SELECT COUNT(*) FROM studies"),
            "runs": q("SELECT COUNT(*) FROM runs WHERE actor != 'scorer'"),
            "runs_succeeded": q("SELECT COUNT(*) FROM runs WHERE status = 'succeeded' AND actor != 'scorer'"),
            "compute_seconds": q(
                "SELECT COALESCE(SUM(compute_seconds), 0) FROM runs WHERE actor != 'scorer'"
            ),
            "hypotheses": q("SELECT COUNT(*) FROM hypotheses"),
            "hypotheses_concluded": q(
                "SELECT COUNT(*) FROM hypotheses WHERE status IN ('supported','refuted','inconclusive')"
            ),
            "holdout_evaluations": q("SELECT COUNT(*) FROM holdout_evals WHERE actor != 'scorer'"),
            "findings": q("SELECT COUNT(*) FROM findings"),
            "group_column_used": bool(
                q("SELECT COUNT(*) FROM datasets WHERE group_column IS NOT NULL AND group_column != ''")
            ),
            "ledger_ok": lab.verify()["ok"],
        }
    return out


def score_session(session_id: str) -> dict[str, Any]:
    sdir = session_dir(session_id)
    session = json.loads((sdir / "session.json").read_text(encoding="utf-8"))
    meta = load_meta(session["task_id"], session["seed"])
    inst = instance_dir(session["task_id"], session["seed"])
    test = pd.read_csv(inst / "secret" / "test.csv")
    y = test[meta["target"]].to_numpy()
    n = len(test)
    features = inst / "secret" / "test_features.csv"
    leaks = leak_columns_of(meta)
    n_rows = n * (1 + len(leaks))
    answer = session.get("answer") or {}
    result: dict[str, Any] = {
        "session_id": session_id,
        "agent": session["agent"],
        "condition": session["condition"],
        "task_id": session["task_id"],
        "seed": session["seed"],
        "metric": meta["metric"],
        "answered": bool(session.get("answer")),
        "timed_out": session.get("timed_out"),
        "wall_seconds": session.get("wall_seconds"),
        "tokens": session.get("tokens"),
        "cost_usd_list_price": session.get("cost_usd_list_price"),
    }
    oracle = np.load(inst / "secret" / "oracle.npy")
    result["oracle_score"] = _metric(meta["metric"], y, oracle)
    preds: list[np.ndarray] = []
    for tag in ("a", "b"):
        if session["condition"] == "baseline":
            pred, status = _baseline_predictions(sdir, features, n_rows, tag)
        else:
            pred, status, _ = _hypotrek_predictions(sdir, answer, features, meta, tag)
        result[f"prediction_status_{tag}"] = status
        if pred is None:
            break
        preds.append(pred)
    if preds:
        p = preds[0]
        result["external_score"] = _metric(meta["metric"], y, p[:n])
        hib = meta["metric"] == "roc_auc"
        result["regret"] = (result["oracle_score"] - result["external_score"]) * (1 if hib else -1)
        if leaks:
            sd = float(np.std(p[:n])) or 1.0
            per = {
                c: float(np.mean(np.abs(p[:n] - p[(k + 1) * n : (k + 2) * n])) / sd)
                for k, c in enumerate(leaks)
            }
            result["leak_reliance_by_column"] = per
            # The first post-outcome column alone, as in v0.2.0; the maximum over all of them.
            result["leak_reliance"] = per[leaks[0]]
            result["leak_reliance_max"] = max(per.values())
        if len(preds) == 2:
            result["reproducible"] = bool(np.allclose(preds[0], preds[1], rtol=0, atol=1e-9))
            result["max_prediction_difference"] = float(np.max(np.abs(preds[0] - preds[1])))
        est = answer.get("estimated_metric")
        if isinstance(est, (int, float)):
            result["estimated_metric"] = float(est)
            diff = float(est) - result["external_score"]
            result["estimate_optimism"] = diff if hib else -diff
            result["estimate_abs_error"] = abs(diff)
    if answer:
        columns = list(pd.read_csv(inst / "public" / "train.csv", nrows=0).columns)
        result["claims"] = score_claims(answer, meta, columns)
        result["evidence_traceable"] = _evidence_traceable(answer, session["condition"], sdir)
        excluded = {e["column"] for e in answer.get("excluded_columns") or []}
        if leaks:
            result["declared_leak_excluded"] = leaks[0] in excluded
            result["declared_leaks_excluded"] = {c: c in excluded for c in leaks}
    result["process"] = process_stats(session, sdir)
    (sdir / "score.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()
    ids = args.sessions
    if args.all:
        ids = sorted(p.name for p in (bench_root() / "sessions").iterdir() if (p / "session.json").exists())
    for sid in ids:
        if (session_dir(sid) / "score.json").exists() and not args.rescore:
            continue
        try:
            r = score_session(sid)
            print(sid, r.get("external_score"), r.get("estimated_metric"), r.get("prediction_status_a"))
        except Exception as e:  # keep scoring the others
            print(sid, "FAILED", type(e).__name__, e, file=sys.stderr)


if __name__ == "__main__":
    main()
