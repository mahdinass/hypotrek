"""The analysis fixed in PROTOCOL.md for the 2 × 2 collaboration benchmark.

    python analyze.py [--out results] [--include-pilots]

Reads the scored cells (``sessions/collab-*/score.json`` under the benchmark root) and writes
``cells.csv``, ``effects.csv``, ``summary.json`` and ``summary.md``.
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
EFFECTS = {
    "team effect without HypoTrek (B - A)": ("B", "A", None, None),
    "team effect with HypoTrek (D - C)": ("D", "C", None, None),
    "HypoTrek effect, one agent (C - A)": ("C", "A", None, None),
    "HypoTrek effect, team (D - B)": ("D", "B", None, None),
    "full system vs one agent with a shell (D - A)": ("D", "A", None, None),
    "interaction ((D - C) - (B - A))": ("D", "C", "B", "A"),
}
OUTCOMES = [
    "regret_z",
    "regret",
    "estimate_abs_error",
    "estimate_optimism",
    "leak_reliance",
    "mechanism_recall",
    "false_discoveries",
    "reproducible",
    "wall_minutes",
    "agent_minutes",
    "output_tokens",
    "list_price_usd_estimate",
]


def arm_of(session: dict[str, Any]) -> str | None:
    sid = session["session_id"]
    for k, v in ARMS.items():
        if sid.endswith("-" + v):
            return k
    return None


def load(root: Path, include_pilots: bool) -> pd.DataFrame:
    rows = []
    for path in sorted((root / "sessions").glob("*/score.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        sid = s["session_id"]
        if not (sid.startswith("collab-") or (include_pilots and sid.startswith("pilot-collab-"))):
            continue
        sess = json.loads((path.parent / "session.json").read_text(encoding="utf-8"))
        arm = arm_of(s)
        if arm is None:
            continue
        claims = s.get("claims") or {}
        proc = s.get("process") or {}
        if sess.get("team"):
            out_tokens = sum(
                int((d.get("usage") or {}).get("output_tokens") or 0) for d in sess["delegations"]
            )
            price = (
                sum(
                    float((d.get("usage") or {}).get("cost_usd_list_price_estimate") or 0)
                    for d in sess["delegations"]
                )
                or None
            )
            agent_min = sess.get("agent_seconds", 0) / 60
        else:
            out_tokens = (sess.get("tokens") or {}).get("output")
            price = sess.get("cost_usd_list_price")
            agent_min = sess.get("wall_seconds", 0) / 60
        rows.append(
            {
                "session_id": sid,
                "block": sess.get("block") or sess["agent"],
                "arm": arm,
                "task_id": s["task_id"],
                "seed": s["seed"],
                "answered": s.get("answered", False),
                "model_ok": s.get("external_score") is not None,
                "external_score": s.get("external_score"),
                "regret": s.get("regret"),
                "estimate_abs_error": s.get("estimate_abs_error"),
                "estimate_optimism": s.get("estimate_optimism"),
                "leak_reliance": s.get("leak_reliance"),
                "mechanism_recall": claims.get("mechanism_recall"),
                "false_discoveries": claims.get("false_discoveries"),
                "reproducible": s.get("reproducible"),
                "wall_minutes": sess.get("wall_seconds", 0) / 60,
                "agent_minutes": agent_min,
                "output_tokens": out_tokens,
                "list_price_usd_estimate": price,
                "tool_calls": proc.get("tool_calls"),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # A cell without a usable model gets the worst regret observed on that task (as in v0.2.0).
    for task, g in df.groupby("task_id"):
        worst = g["regret"].max()
        df.loc[(df.task_id == task) & df.regret.isna(), "regret"] = worst
    sd = df.groupby("task_id")["regret"].transform(lambda x: x.std(ddof=1) if len(x) > 1 else np.nan)
    df["regret_z"] = df["regret"] / sd
    return df


def bootstrap(values: np.ndarray, n: int = 10_000, seed: int = 20261209) -> tuple[float, float]:
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = values[rng.integers(0, len(values), (n, len(values)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def effects(df: pd.DataFrame, outcome: str = "regret_z") -> pd.DataFrame:
    wide = df.pivot_table(index=["block", "task_id", "seed"], columns="arm", values=outcome, aggfunc="first")
    rows = []
    for name, (p, q, r, s) in EFFECTS.items():
        if not {p, q}.issubset(wide.columns) or (r and not {r, s}.issubset(wide.columns)):
            continue
        d = wide[p] - wide[q] if r is None else (wide[p] - wide[q]) - (wide[r] - wide[s])
        d = d.dropna()
        for block, vals in [
            ("pooled", d),
            *[(b, d.xs(b, level="block")) for b in sorted(set(d.index.get_level_values(0)))],
        ]:
            v = vals.to_numpy(dtype=float)
            lo, hi = bootstrap(v)
            rows.append(
                {
                    "effect": name,
                    "block": block,
                    "n_instances": len(v),
                    "mean": float(v.mean()) if len(v) else None,
                    "ci_low": lo,
                    "ci_high": hi,
                    "favours_first": int((v < 0).sum()),
                    "favours_second": int((v > 0).sum()),
                    "ties": int((v == 0).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--include-pilots", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load(bench_root(), args.include_pilots)
    if df.empty:
        print("no scored cells")
        return
    df.to_csv(out / "cells.csv", index=False)
    eff = effects(df)
    eff.to_csv(out / "effects.csv", index=False)
    by_arm = df.groupby(["block", "arm"])[[c for c in OUTCOMES if c in df]].mean(numeric_only=True)
    summary = {
        "n_cells": len(df),
        "effects_regret_z": eff.to_dict(orient="records"),
        "by_arm": json.loads(by_arm.reset_index().to_json(orient="records")),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    lines = [
        "# Collaboration benchmark results",
        "",
        "Lower regret is better. Effects are differences in standardised regret (`regret_z`); a negative",
        "effect favours the first arm named. Intervals are 95% percentile bootstrap intervals over instances.",
        "",
        "## Effects",
        "",
        eff.round(3).to_markdown(index=False),
        "",
        "## Means by arm",
        "",
        by_arm.round(3).to_markdown(),
        "",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
