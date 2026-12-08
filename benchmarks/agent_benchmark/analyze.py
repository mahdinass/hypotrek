"""Turn the scored sessions into the tables and tests named in PROTOCOL.md.

    python analyze.py [--out results]

Reads every ``sessions/*/score.json`` under the benchmark root except pilot sessions, and
``reference_baselines.json`` if it exists. Writes ``sessions.csv``, ``paired.csv``,
``summary.json`` and ``summary.md`` to the output folder (default: ``results`` next to this file).

The analysis is the one fixed in PROTOCOL.md before the main run:

* The unit is a (task, seed) pair: the same instance solved by the same agent with and without
  HypoTrek. Differences are always HypoTrek minus baseline.
* Primary outcome: regret on the external test set (distance to the oracle, oriented so that
  lower is better), divided by the standard deviation of regret over all sessions of that task so
  that tasks can be pooled. A session with no usable final model gets the worst regret observed
  on that task.
* For each agent and pooled: mean paired difference, a 95% bootstrap interval over pairs
  (10,000 resamples) and an exact Wilcoxon signed-rank p-value. Secondary outcomes get the same
  treatment and are reported without multiplicity correction, as exploratory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from common import AGENTS, bench_root
from scipy import stats

HERE = Path(__file__).resolve().parent

# name -> (column, lower_is_better, description)
OUTCOMES: dict[str, tuple[str, bool, str]] = {
    "regret_z": ("regret_z", True, "External regret, standardised within task (primary)"),
    "regret": ("regret", True, "External regret in metric units"),
    "leak_reliance": ("leak_reliance", True, "Prediction shift when the post-outcome column is re-permuted"),
    "estimate_abs_error": (
        "estimate_abs_error",
        True,
        "Absolute error of the agent's own performance estimate",
    ),
    "estimate_optimism": (
        "estimate_optimism",
        True,
        "Optimism of the agent's estimate (positive = too rosy)",
    ),
    "mechanism_recall": ("mechanism_recall", False, "Share of planted mechanisms recovered"),
    "false_discoveries": ("false_discoveries", True, "Effect claims about pure-noise columns"),
    "reproducible": ("reproducible", False, "Final pipeline gives the same predictions twice"),
    "wall_minutes": ("wall_minutes", True, "Wall-clock minutes"),
    "output_tokens": ("output_tokens", True, "Output tokens"),
}


def load_sessions(root: Path, include_pilots: bool = False) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "sessions").glob("*/score.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        if s["session_id"].startswith("pilot") and not include_pilots:
            continue
        claims = s.get("claims") or {}
        rows.append(
            {
                "session_id": s["session_id"],
                "agent": s["agent"],
                "condition": s["condition"],
                "task_id": s["task_id"],
                "seed": s["seed"],
                "metric": s["metric"],
                "answered": s.get("answered", False),
                "timed_out": s.get("timed_out", False),
                "model_ok": s.get("external_score") is not None,
                "external_score": s.get("external_score"),
                "oracle_score": s.get("oracle_score"),
                "regret": s.get("regret"),
                "leak_reliance": s.get("leak_reliance"),
                "estimate_abs_error": s.get("estimate_abs_error"),
                "estimate_optimism": s.get("estimate_optimism"),
                "mechanism_recall": claims.get("mechanism_recall"),
                "false_discoveries": claims.get("false_discoveries"),
                "reproducible": None if s.get("reproducible") is None else float(s["reproducible"]),
                "declared_leak_excluded": s.get("declared_leak_excluded"),
                "wall_minutes": (s.get("wall_seconds") or math.nan) / 60,
                "output_tokens": (s.get("tokens") or {}).get("output"),
                "cost_usd_list_price": s.get("cost_usd_list_price"),
                "tool_calls": (s.get("process") or {}).get("tool_calls"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Worst-case imputation for sessions without a usable model, then standardise within task.
    worst = df.groupby("task_id")["regret"].transform("max")
    df["regret_imputed"] = df["regret"].isna()
    df["regret"] = df["regret"].fillna(worst)
    sd = df.groupby("task_id")["regret"].transform("std").replace(0, np.nan)
    df["regret_z"] = df["regret"] / sd
    return df


def paired(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["agent", "task_id", "seed"]
    cols = [spec[0] for spec in OUTCOMES.values()]
    wide = df.pivot_table(index=keys, columns="condition", values=cols, aggfunc="first")
    out = pd.DataFrame(index=wide.index)
    for c in cols:
        if (c, "hypotrek") in wide.columns and (c, "baseline") in wide.columns:
            out[c] = wide[(c, "hypotrek")] - wide[(c, "baseline")]
    return out.reset_index()


def bootstrap_ci(x: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    if len(x) < 2:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(x: np.ndarray) -> float:
    x = x[x != 0]
    if len(x) < 2:
        return math.nan
    return float(stats.wilcoxon(x, method="exact" if len(x) <= 25 else "auto").pvalue)


def summarise(pairs: pd.DataFrame) -> list[dict[str, Any]]:
    out = []
    groups = [(a, pairs[pairs.agent == a]) for a in AGENTS] + [("pooled", pairs)]
    for name, (col, lower, desc) in OUTCOMES.items():
        if col not in pairs:
            continue
        for agent, g in groups:
            x = g[col].dropna().to_numpy(dtype=float)
            lo, hi = bootstrap_ci(x)
            better = (x < 0) if lower else (x > 0)
            worse = (x > 0) if lower else (x < 0)
            out.append(
                {
                    "outcome": name,
                    "description": desc,
                    "lower_is_better": lower,
                    "agent": agent,
                    "n_pairs": int(len(x)),
                    "mean_diff": float(x.mean()) if len(x) else math.nan,
                    "ci95_low": lo,
                    "ci95_high": hi,
                    "wilcoxon_p": wilcoxon_p(x),
                    "hypotrek_better": int(better.sum()),
                    "hypotrek_worse": int(worse.sum()),
                    "ties": int(len(x) - better.sum() - worse.sum()),
                }
            )
    return out


def condition_table(df: pd.DataFrame) -> pd.DataFrame:
    agg = {
        "external_score": "mean",
        "regret": "mean",
        "model_ok": "mean",
        "answered": "mean",
        "leak_reliance": "mean",
        "declared_leak_excluded": "mean",
        "estimate_abs_error": "mean",
        "mechanism_recall": "mean",
        "false_discoveries": "mean",
        "reproducible": "mean",
        "wall_minutes": "mean",
        "output_tokens": "mean",
        "cost_usd_list_price": "mean",
    }
    d = df.copy()
    for c in ("answered", "model_ok", "declared_leak_excluded"):
        d[c] = d[c].astype(float)
    t = d.groupby(["task_id", "agent", "condition"]).agg({**agg, "session_id": "count"})
    return t.rename(columns={"session_id": "n"}).reset_index()


def _fmt(v: Any, digits: int = 3) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def markdown(df: pd.DataFrame, summary: list[dict], cond: pd.DataFrame, refs: list[dict] | None) -> str:
    lines = ["# Agent benchmark results", ""]
    lines.append(
        f"{len(df)} scored sessions; {int((~df.model_ok).sum())} without a usable final model, "
        f"{int(df.timed_out.sum())} timed out."
    )
    lines += ["", "## Paired differences (HypoTrek minus baseline)", ""]
    lines.append("| outcome | agent | pairs | mean diff | 95% CI | Wilcoxon p | better / worse / tie |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in summary:
        lines.append(
            f"| {r['outcome']}{' (lower better)' if r['lower_is_better'] else ''} | {r['agent']} | {r['n_pairs']} | "
            f"{_fmt(r['mean_diff'])} | [{_fmt(r['ci95_low'])}, {_fmt(r['ci95_high'])}] | {_fmt(r['wilcoxon_p'])} | "
            f"{r['hypotrek_better']} / {r['hypotrek_worse']} / {r['ties']} |"
        )
    lines += ["", "## Means by task, agent and condition", ""]
    cols = list(cond.columns)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, row in cond.iterrows():
        lines.append("| " + " | ".join(_fmt(row[c]) for c in cols) + " |")
    if refs:
        lines += ["", "## Non-agent reference points (mean over seeds)", ""]
        r = (
            pd.DataFrame(refs)
            .groupby(["task_id", "variant"])[["external_score", "regret", "estimate_optimism"]]
            .mean()
        )
        lines.append("| task | variant | external score | regret | estimate optimism |")
        lines.append("|---|---|---|---|---|")
        for (task, variant), row in r.iterrows():
            lines.append(
                f"| {task} | {variant} | {_fmt(row.external_score)} | {_fmt(row.regret)} | {_fmt(row.estimate_optimism)} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--include-pilots", action="store_true", help="for testing the script only")
    args = ap.parse_args()
    root = bench_root()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_sessions(root, args.include_pilots)
    if df.empty:
        raise SystemExit("no scored sessions found")
    pairs = paired(df)
    summary = summarise(pairs)
    cond = condition_table(df)
    ref_path = root / "reference_baselines.json"
    refs = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None
    df.to_csv(out / "sessions.csv", index=False)
    pairs.to_csv(out / "paired.csv", index=False)
    cond.to_csv(out / "by_condition.csv", index=False)
    (out / "summary.json").write_text(
        json.dumps({"paired": summary, "references": refs}, indent=2), encoding="utf-8"
    )
    (out / "summary.md").write_text(markdown(df, summary, cond, refs), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
