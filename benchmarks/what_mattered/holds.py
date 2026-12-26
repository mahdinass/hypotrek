"""Does the error over batteries show which verdicts hold on other batteries?

usage: holds.py RERUN_DIR

Splits all batteries of a model in two halves many times. The verdict "matters" (over 10% of the improvement is lost without the
change) and its error come from one half, and are checked on the other. The two sets were tuned on or not; both are used here.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from behaviour import Case

LINE, SPLITS = 0.10, 500


def main() -> None:
    cases = [Case(f) for f in sorted(Path(sys.argv[1]).iterdir()) if (f / "names.json").exists()]
    r, rows = np.random.default_rng(0), []
    for c in cases:
        e = {
            k: np.concatenate([c.off(k, "val"), c.off(k, "hidden")], axis=1)
            for k in ("final", "start", *c.settings)
        }
        n = e["final"].shape[1]
        # Per change: how far each battery, and each seed, is from the line.
        over = {k: (e[k] - e["final"]) - LINE * (e["start"] - e["final"]) for k in c.settings}
        for s in range(SPLITS):
            o = r.permutation(n)
            a, b = o[: n // 2], o[n // 2 :]
            whole = (e["start"] - e["final"])[:, a].mean()
            for k, d in over.items():
                here, there = d[:, a].mean(), d[:, b].mean()
                rows.append(
                    {
                        "model": c.lab,
                        "change": k,
                        "split": s,
                        "holds": (here > 0) == (there > 0),
                        "margin": abs(here) / whole,
                        "seeds": abs(here) / (d[:, a].mean(1).std(ddof=1) / math.sqrt(len(d))),
                        "batteries": abs(here) / (d[:, a].mean(0).std(ddof=1) / math.sqrt(len(a))),
                    }
                )
    t = pd.DataFrame(rows)
    print(
        f"all verdicts: {t['holds'].mean():.1%} hold ({t['change'].groupby(t['model']).nunique().sum()} changes, {SPLITS} splits)"
    )
    by = t["model"].unique()

    def line(name: str, x: pd.Series) -> None:
        each = ", ".join(f"{m} {t.loc[x & (t['model'] == m), 'holds'].mean():.1%}" for m in by)
        print(
            f"{name:45s} {x.mean():.0%} of the verdicts, hold {t.loc[x, 'holds'].mean():.1%} ({each}); the others {t.loc[~x, 'holds'].mean():.1%}"
        )

    line("clear over seeds (2 se)", t["seeds"] >= 2)
    sure = t["batteries"] >= 2
    line("clear over batteries (2 se)", sure)
    for m in ("margin", "seeds"):
        line(f"as many, picked by {m} alone", t[m] >= t[m].quantile(1 - sure.mean()))
    # By split: how often are all clear verdicts of one model right?
    print("clear verdicts that fail, by change:")
    f = t[sure & ~t["holds"]].groupby(["model", "change"]).size() / SPLITS
    print(f.sort_values(ascending=False).head(8).round(3).to_string())


if __name__ == "__main__":
    main()
