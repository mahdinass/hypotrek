"""Where does the gain of the memory arm come from: the earlier projects, or the tricks that go with them?

usage: tricks.py OUT_DIR MEMORY_DIR OLD_DIR [--divisions 8] [--parallel 4]

Decided on after the result of the test was known, so it explains the result and is not a part of the test. OUT_DIR holds the
sessions and wide.jsonl, OLD_DIR the earlier sessions that MEMORY_DIR was made of. No Claude. On the same divisions as
wide.py it also measures

- fresh and notes, with their models trained on the training and validation batteries together ("all data")
- the same, combined by the median with the page's three earlier projects
- the page's three alone, with all data: no session at all
- hypotrek without its setting all_data

Every training is kept in OUT_DIR/tricks, so the script can be stopped and started again.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from batteries import split
from blend import first_on_page
from picks import predictions
from solve import handed_in
from wide import FIRST


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("memory", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--divisions", type=int, default=8)
    p.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    out = a.out.resolve()
    kept = out / "tricks"
    kept.mkdir(exist_ok=True)
    wide = [json.loads(x) for x in (out / "wide.jsonl").read_text(encoding="utf-8").splitlines()]
    known = {(r["lab"], r["round"], r["arm"], r["recipe"], r["division"]): r["hidden"] for r in wide}
    places = sorted({(r["lab"], r["round"]) for r in wide})
    new = list(range(FIRST, FIRST + a.divisions))
    jobs: dict[tuple, tuple] = {}
    off: set[tuple[str, int]] = set()  # where hypotrek has all_data, so that it can be switched off
    for lab, r in places:
        for d in [r, *new]:
            for i, name in enumerate(first_on_page(a.memory.resolve(), lab)[:3], 1):
                folder = a.old.resolve() / name
                jobs[lab, d, f"page {i}"] = (folder, handed_in(folder / "handed_in")[1], True)
            for arm in ("fresh", "notes"):
                folder = out / f"{lab}-r{r}-{arm}"
                jobs[lab, d, f"{arm} {r}"] = (folder, handed_in(folder / "handed_in")[1], True)
            folder = out / f"{lab}-r{r}-hypotrek"
            start, best = handed_in(folder / "handed_in")
            if best.get("all_data"):
                off.add((lab, r))
                without = {**best, "all_data": start.get("all_data", False)}
                jobs[lab, d, f"hypotrek {r}"] = (folder, without, False)
    tables = {x: split(*x) for x in {(lab, d) for lab, d, _ in jobs}}

    def work(key: tuple) -> pd.DataFrame | None:
        lab, d, what = key
        folder, settings, all_data = jobs[key]
        file = kept / f"{lab}-{d}-{what.replace(' ', '-')}.csv"
        if not file.exists():
            t = tables[lab, d]
            if all_data:
                t = {**t, "train": pd.concat([t["train"], t["val"]], ignore_index=True)}
            found = predictions(folder, settings, t)
            if found is None:
                print("cannot be trained:", *key, flush=True)
                return None
            found[["cell", "cycle", "cycles_left", "predicted"]].to_csv(file, index=False)
        return pd.read_csv(file)

    print(f"{len(jobs)} trainings, {len(list(kept.glob('*.csv')))} done already", flush=True)
    with ThreadPoolExecutor(a.parallel) as pool:
        got = dict(zip(jobs, pool.map(work, jobs)))

    def error(lab: str, d: int, members: list[str]) -> float | None:
        found = [got[lab, d, m] for m in members]
        if any(t is None for t in found):
            return None
        miss = (found[0]["cycles_left"] - np.median([t["predicted"] for t in found], axis=0)).abs()
        return float(miss.groupby(found[0]["cell"]).mean().filter(regex="^hidden/").mean())

    page = ["page 1", "page 2", "page 3"]
    ways: dict[str, dict[tuple[str, int], tuple[float, float]]] = {}
    for lab, r in places:
        divisions = [r, *new]
        today = {
            d: st.median(e for (x, _, _, k, y), e in known.items() if (x, k, y) == (lab, "start", d) and e)
            for d in divisions
        }
        errors = {
            arm: [known[lab, r, arm, "best", d] for d in divisions] for arm in ("fresh", "notes", "hypotrek")
        }
        for arm in ("fresh", "notes"):
            errors[f"{arm}, all data"] = [error(lab, d, [f"{arm} {r}"]) for d in divisions]
            errors[f"{arm} + page's three, all data"] = [
                error(lab, d, [f"{arm} {r}", *page]) for d in divisions
            ]
        errors["page's three, all data, no session"] = [error(lab, d, page) for d in divisions]
        errors["hypotrek without all data"] = (
            [error(lab, d, [f"hypotrek {r}"]) for d in divisions] if (lab, r) in off else errors["hypotrek"]
        )
        for way, found in errors.items():
            gains = [max(-1.0, 1 - e / today[d]) if e else -1.0 for e, d in zip(found, divisions)]
            ways.setdefault(way, {})[lab, r] = (gains[0], st.fmean(gains))

    def against(one: str, two: str, i: int = 1) -> str:
        d = [ways[one][x][i] - ways[two][x][i] for x in places]
        se = st.stdev(d) / len(d) ** 0.5
        return f"{st.fmean(d):+.1%} (se {se:.1%}), better in {sum(x > 0 for x in d)} of {len(d)}"

    print(
        "\n| Way | all divisions | own division | against fresh | against fresh, all data |\n"
        + "|---" * 5
        + "|"
    )
    for way, found in ways.items():
        cells = [f"{st.fmean(x[i] for x in found.values()):.1%}" for i in (1, 0)]
        print(
            f"| {way} | "
            + " | ".join([*cells, against(way, "fresh"), against(way, "fresh, all data")])
            + " |"
        )
    print("\nhypotrek against each way, all divisions; own division")
    for way in (w for w in ways if w != "hypotrek"):
        print(f"- {way}: {against('hypotrek', way)}; {against('hypotrek', way, 0)}")
    (out / "tricks.json").write_text(
        json.dumps({w: {f"{x}-r{r}": g for (x, r), g in v.items()} for w, v in ways.items()}, indent=1),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
