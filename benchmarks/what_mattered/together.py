"""Undo the quiet but active changes together: does one run show that some of them cover for each other, and which?

usage: together.py CASES_DIR RERUN_DIR OUT_DIR [--parallel 4]

A set whose error is more than 10% of the improvement above the sum of its single changes is made smaller by delta debugging, until
every part of it is needed. Sets that rerun.py did not train are trained here, without Claude, and kept beside the others.
"""

from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grade
import numpy as np
import pandas as pd
from behaviour import FIRST, Case
from plan40 import ACTIVE, BUDGET, LINE, Saved
from rerun import one


def smaller(group: tuple[str, ...], fails) -> tuple[str, ...]:
    """Zeller's delta debugging: a part of the group that still fails, and no longer does without any piece of it."""
    n = 2
    while len(group) > 2:
        size = -(-len(group) // n)
        parts = [group[i : i + size] for i in range(0, len(group), size)]
        rests = [tuple(x for x in group if x not in p) for p in parts] if n > 2 else []
        for new, k in [*((p, 2) for p in parts), *((r, max(n - 1, 2)) for r in rests)]:
            if len(new) > 1 and fails(new):
                group, n = new, k
                break
        else:
            if n >= len(group):
                break
            n = min(len(group), 2 * n)
    return group


def chain(m: Saved, c: Case, case: Path, folder: Path, seed: int) -> dict:
    start, final = (json.loads((case / f"{x}.json").read_text(encoding="utf-8")) for x in ("start", "final"))
    whole = (
        c.overall("start", "val", 5, c.other is not None).mean()
        - c.overall("final", "val", 5, c.other is not None).mean()
    )
    centre = c.overall("final", "val", 5, c.other is not None).mean()
    own = (m.final[seed] + m.more[:2].sum()) / 3
    singles = {k: m.one[i, seed] - own for i, k in enumerate(m.changes)}
    moved = np.abs(m.at[:, seed] - m.at_final[[seed, 5, 6]].mean(0)).mean(1)
    group = tuple(k for i, k in enumerate(m.changes) if singles[k] < LINE and moved[i] >= ACTIVE)
    pairs = {tuple(m.changes[x] for x in p): i for i, p in enumerate(m.pairs)}
    tried: dict[tuple[str, ...], float] = {}
    weights = c.parts["val"][1]

    def excess(s: tuple[str, ...]) -> float:
        s = tuple(sorted(s))
        if s not in tried:
            if s in pairs:
                error = m.two[pairs[s], seed]
            else:
                to = folder / f"{'+'.join(s)}--{FIRST + seed}.npz"
                problem = one(case, folder / "tables", grade.back(final, start, list(s)), FIRST + seed, to)
                if problem:
                    raise SystemExit(problem)
                error = ((np.abs(np.load(to)["predicted"] - c.y) @ weights.T).mean() - centre) / whole
            tried[s] = float(error - own - sum(singles[k] for k in s))
        return tried[s]

    rest = [x for x in range(5) if x != seed]
    size = np.abs(m.effect[:, rest].mean(1))
    important = {p for p, i in pairs.items() if m.clear[i] and size[i] >= LINE}
    alone = {k: m.one[i, rest].mean() for i, k in enumerate(m.changes)}
    backups = {
        p
        for p in important
        if alone[p[0]] < LINE and alone[p[1]] < LINE and m.two[pairs[p], rest].mean() > LINE
    }
    row = {"model": m.lab, "seed": FIRST + seed, "group": "+".join(group), "size": len(group)}
    row["backups"] = "; ".join("+".join(p) for p in sorted(backups))
    row["backups in group"] = sum(set(p) <= set(group) for p in backups)
    row["excess"] = round(excess(group), 3) if len(group) > 1 else 0.0
    end: tuple[str, ...] = ()
    if row["excess"] > LINE:
        end = tuple(sorted(smaller(group, lambda s: excess(s) > LINE)))
    row |= {"ends at": "+".join(end), "important": end in important, "is a backup": end in backups}
    row["runs"] = len(tried)
    row["budget"] = BUDGET - 4 - len(m.changes)
    print(row, flush=True)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("rerun", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    marked = pd.read_csv(a.out / "pairs_marked.csv")
    jobs = []
    for folder in sorted(x for x in a.rerun.resolve().iterdir() if (x / "names.json").exists()):
        c = Case(folder)
        jobs += [(Saved(c, marked), c, a.cases.resolve() / folder.name, folder, seed) for seed in range(5)]
    order = [x for g in itertools.zip_longest(jobs[5:10], jobs[10:], jobs[:5]) for x in g if x]
    with ThreadPoolExecutor(a.parallel) as pool:
        rows = list(pool.map(lambda j: chain(*j), order))
    t = pd.DataFrame(rows).sort_values(["model", "seed"])
    t.to_csv(a.out / "together.csv", index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
