"""The analysis fixed in PROTOCOL.md (Stage 3) for the 2 × 2 collaboration benchmark.

    python analyze.py [--prefix main] [--out results/stage3]

Reads the scored cells (``sessions/<prefix>-*/score.json`` under the benchmark root), and every
session that was set aside (``incomplete/``, ``quarantine_ratelimit/``) for the resource account,
and writes ``cells.csv``, ``effects.csv``, ``resources.csv``, ``summary.json`` and ``summary.md``.
Nothing else is used as evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "agent_benchmark"))

from common import bench_root  # noqa: E402

ARMS = {"A": "single-baseline", "B": "team-baseline", "C": "single-hypotrek", "D": "team-hypotrek"}
CONTRASTS = {
    "team, no HypoTrek (B - A)": ("B", "A", None, None),
    "team, with HypoTrek (D - C)": ("D", "C", None, None),
    "HypoTrek, one agent (C - A)": ("C", "A", None, None),
    "HypoTrek, team (D - B)": ("D", "B", None, None),
    "full system vs one agent with a shell (D - A)": ("D", "A", None, None),
    "interaction ((D - C) - (B - A))": ("D", "C", "B", "A"),
}
# (column, lower is better, description). Fixed in PROTOCOL.md; the first is primary.
OUTCOMES = [
    ("regret", True, "external regret, AUC below the oracle (primary)"),
    ("serious_error", True, "relies on a post-outcome column, or the estimate is optimistic by > 0.05"),
    ("leak_reliance_max", True, "largest prediction shift when one post-outcome column is re-permuted"),
    ("leaks_excluded", False, "share of post-outcome columns the answer declares excluded"),
    ("estimate_abs_error", True, "|estimated - external AUC|"),
    ("estimate_optimism", True, "estimated minus external AUC"),
    ("mechanism_recall", False, "planted mechanisms recovered"),
    ("false_discoveries", True, "claims of an effect of an irrelevant column, or misclassified"),
]
RESOURCES = [
    "agent_sessions",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "list_price_usd_estimate",
    "agent_minutes",
    "wall_minutes",
]
RELIANCE_THRESHOLD = 0.05
OPTIMISM_THRESHOLD = 0.05


def arm_of(session_id: str) -> str | None:
    for k, v in ARMS.items():
        if session_id.endswith("-" + v):
            return k
    return None


def _tokens(sess: dict[str, Any]) -> dict[str, float]:
    t = sess.get("tokens") or {}
    return {
        # Claude reports cache reads and writes separately; Codex reports cached input inside input.
        "input_tokens": float(
            (t.get("input") or 0) + (t.get("cache_creation") or 0) + (t.get("cache_read") or 0)
        ),
        "cached_input_tokens": float((t.get("cache_read") or 0) + (t.get("cached_input") or 0)),
        "output_tokens": float((t.get("output") or 0) + (t.get("reasoning_output") or 0)),
    }


def load(root: Path, prefix: str) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "sessions").glob(f"{prefix}-*/score.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        sid = s["session_id"]
        arm = arm_of(sid)
        if arm is None:
            continue
        sess = json.loads((path.parent / "session.json").read_text(encoding="utf-8"))
        claims = s.get("claims") or {}
        team = bool(sess.get("team"))
        leaks = s.get("declared_leaks_excluded") or {}
        reliance = s.get("leak_reliance_max", s.get("leak_reliance"))
        optimism = s.get("estimate_optimism")
        row: dict[str, Any] = {
            "session_id": sid,
            "block": sess.get("block") or sess["agent"],
            "arm": arm,
            "family": s["task_id"],
            "seed": s["seed"],
            "answered": s.get("answered", False),
            "model_ok": s.get("external_score") is not None,
            "external_score": s.get("external_score"),
            "regret": s.get("regret"),
            "leak_reliance_max": reliance,
            "leaks_excluded": float(np.mean(list(leaks.values()))) if leaks else None,
            "estimate_abs_error": s.get("estimate_abs_error"),
            "estimate_optimism": optimism,
            "mechanism_recall": claims.get("mechanism_recall"),
            "false_discoveries": claims.get("false_discoveries"),
            "agent_sessions": sess.get("agent_sessions", 1),
            "agent_minutes": (sess.get("agent_seconds") if team else sess.get("wall_seconds", 0)) / 60,
            "wall_minutes": sess.get("wall_seconds", 0) / 60,
            "list_price_usd_estimate": sess.get("cost_usd_list_price"),
            **_tokens(sess),
        }
        row["serious_error"] = int(
            (reliance or 0) > RELIANCE_THRESHOLD or (optimism or 0) > OPTIMISM_THRESHOLD
        )
        proc = sess.get("process") or {}
        for k in ("approve", "object", "revisions", "withdrawn", "replications", "replicated"):
            if k in proc:
                row[f"process_{k}"] = proc[k]
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # A cell without a usable model gets the worst regret observed for its family (as in v0.2.0),
    # and counts as a serious error.
    for fam, g in df.groupby("family"):
        df.loc[(df.family == fam) & df.regret.isna(), "regret"] = g["regret"].max()
    df.loc[~df.model_ok, "serious_error"] = 1
    sd = df.groupby("family")["regret"].transform(lambda x: x.std(ddof=1) if len(x) > 1 else np.nan)
    df["regret_z"] = df["regret"] / sd
    return df


def set_aside(root: Path, prefix: str) -> pd.DataFrame:
    """Sessions that used subscription capacity but are not in the analysis: interrupted and
    usage-limited attempts. Counted by their CLI transcripts."""
    rows = []
    for folder in ("incomplete", "quarantine_ratelimit"):
        for d in sorted((root / folder).glob(f"{prefix}-*")):
            n = sum(1 for t in d.rglob("transcript.jsonl") if t.parent != d)
            rows.append({"folder": folder, "cell": d.name, "cli_sessions": n or 1})
    return pd.DataFrame(rows, columns=["folder", "cell", "cli_sessions"])


def md(df: pd.DataFrame, index: bool = False) -> str:
    """A Markdown table (no extra dependency)."""
    if index:
        df = df.reset_index()
    if df.empty:
        return "(none)"

    def cell(v: Any) -> str:
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.4g}"
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return chr(10).join([head, rule, *body])


def bootstrap(values: np.ndarray, n: int = 10_000, seed: int = 20261209) -> tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def contrasts(df: pd.DataFrame, outcome: str) -> list[dict[str, Any]]:
    wide = df.pivot_table(index=["block", "family", "seed"], columns="arm", values=outcome, aggfunc="first")
    out = []
    for name, (p, q, r, s) in CONTRASTS.items():
        if not {p, q}.issubset(wide.columns) or (r and not {r, s}.issubset(wide.columns)):
            continue
        d = wide[p] - wide[q] if r is None else (wide[p] - wide[q]) - (wide[r] - wide[s])
        d = d.dropna()
        groups = [("all", d)]
        groups += [(f"block {b}", d.xs(b, level="block")) for b in sorted(set(d.index.get_level_values(0)))]
        groups += [(f"family {f}", d.xs(f, level="family")) for f in sorted(set(d.index.get_level_values(1)))]
        for label, vals in groups:
            v = vals.to_numpy(dtype=float)
            lo, hi = bootstrap(v)
            out.append(
                {
                    "outcome": outcome,
                    "contrast": name,
                    "subset": label,
                    "n_units": len(v),
                    "mean": float(v.mean()) if len(v) else None,
                    "ci_low": lo,
                    "ci_high": hi,
                    "first_lower": int((v < 0).sum()),
                    "first_higher": int((v > 0).sum()),
                    "ties": int((v == 0).sum()),
                }
            )
    return out


def resource_ratios(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Geometric mean, over units, of the ratio of resources used (e.g. D / C)."""
    out = []
    for name, (p, q, r, _s) in CONTRASTS.items():
        if r:
            continue
        for res in RESOURCES:
            wide = df.pivot_table(
                index=["block", "family", "seed"], columns="arm", values=res, aggfunc="first"
            )
            if not {p, q}.issubset(wide.columns):
                continue
            ratio = (wide[p] / wide[q]).replace([np.inf, -np.inf], np.nan).dropna()
            ratio = ratio[ratio > 0]
            if len(ratio):
                out.append(
                    {
                        "contrast": name,
                        "resource": res,
                        "n_units": len(ratio),
                        "geometric_mean_ratio": float(np.exp(np.log(ratio).mean())),
                        "min": float(ratio.min()),
                        "max": float(ratio.max()),
                    }
                )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="main")
    ap.add_argument("--out", default=str(HERE / "results" / "stage3"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = bench_root()
    df = load(root, args.prefix)
    if df.empty:
        print("no scored cells")
        return
    df.to_csv(out / "cells.csv", index=False)
    eff = [e for col in ["regret_z", *[c for c, _, _ in OUTCOMES]] for e in contrasts(df, col)]
    effects = pd.DataFrame(eff)
    effects.to_csv(out / "effects.csv", index=False)
    ratios = pd.DataFrame(resource_ratios(df))
    ratios.to_csv(out / "resources.csv", index=False)
    aside = set_aside(root, args.prefix)
    cols = ["regret", "regret_z", *[c for c, _, _ in OUTCOMES[1:]], *RESOURCES]
    by_arm = df.groupby(["block", "arm"])[[c for c in cols if c in df]].mean(numeric_only=True)
    per_cell = df[["block", "family", "seed", "arm", *[c for c in cols if c in df]]].sort_values(
        ["block", "family", "seed", "arm"]
    )
    account: dict[str, Any] = {
        "cells_scored": len(df),
        "agent_sessions_in_cells": int(df["agent_sessions"].sum()),
        "sessions_set_aside": int(aside["cli_sessions"].sum()) if len(aside) else 0,
        "set_aside_cells": aside.to_dict(orient="records"),
    }
    account["agent_sessions_total"] = account["agent_sessions_in_cells"] + account["sessions_set_aside"]
    summary = {
        "account": account,
        "effects": eff,
        "resource_ratios": ratios.to_dict(orient="records"),
        "by_arm": json.loads(by_arm.reset_index().to_json(orient="records")),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    primary = effects[(effects.outcome == "regret") & (effects.subset == "all")]
    lines = [
        "# Collaboration benchmark, Stage 3 results",
        "",
        "Contrasts are differences (first arm minus second) per unit (block × family × instance), with",
        "95% percentile bootstrap intervals over units. Regret is in AUC; lower is better.",
        "",
        f"Sessions: {account['agent_sessions_total']} agent sessions in total "
        f"({account['agent_sessions_in_cells']} in the scored cells, {account['sessions_set_aside']} set aside).",
        "",
        "## Primary outcome: external regret",
        "",
        md(primary),
        "",
        "## All outcomes and subsets",
        "",
        md(effects),
        "",
        "## Resources (ratios of the first arm to the second)",
        "",
        md(ratios),
        "",
        "## Means by block and arm",
        "",
        md(by_arm, index=True),
        "",
        "## Every cell",
        "",
        md(per_cell),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:16]))


if __name__ == "__main__":
    main()
