"""What is the best way to use experience? Several ways to combine earlier projects with a session's own model.

usage: blend.py OUT_DIR MEMORY_DIR [--own DIR] [--first 3] [--median] [--parallel 8]

Uses finished sessions and no Claude. On every division, the three projects that the page of experience puts first are
trained, and what the two sessions on that division handed in, once on the training batteries and once on the
training and validation batteries together ("all data"). Then their predictions are averaged in a few simple ways, and the
error on the hidden batteries is compared. Writes blend.jsonl and prints the table. OUT_DIR holds the earlier sessions. With
--own, the sessions' own models come from another folder of sessions, on other divisions.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from batteries import split
from picks import predictions
from solve import handed_in


def first_on_page(memory: Path, lab: str) -> list[str]:
    key = json.loads((memory / f"{lab}-key.json").read_text(encoding="utf-8"))
    text = (memory / lab / "brain" / "EXPERIENCE.md").read_text(encoding="utf-8")
    first = re.findall(r"^\d+\. \*\*(.+?)\*\*", text, flags=re.MULTILINE)
    after = re.search(r"^After these, in order: (.+)\.$", text, flags=re.MULTILINE)
    return [key[x] for x in first + (after[1].split(", ") if after else [])]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("memory", type=Path)
    p.add_argument("--own", type=Path)
    p.add_argument(
        "--median", action="store_true", help="combine the predictions by the median, as HypoTrek does"
    )
    p.add_argument("--first", type=int, default=3, help="how many projects of the page to train")
    p.add_argument("--parallel", type=int, default=8)
    a = p.parse_args()
    out, memory = a.out.resolve(), a.memory.resolve()
    own_out = (a.own or a.out).resolve()
    sessions = [json.loads(x) for x in (own_out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    places = sorted({(s["lab"], s["round"]) for s in sessions})
    arms = list(dict.fromkeys(s["arm"] for s in sessions))
    if not a.own and (memory / "XJTU-key.json").exists() and not any(lab == "XJTU" for lab, _ in places):
        places += [("XJTU", r) for r in range(4)]  # nobody worked there: only the earlier projects
    jobs = []
    for lab, r in places:
        tables = split(lab, r)
        more = {**tables, "train": pd.concat([tables["train"], tables["val"]], ignore_index=True)}
        members = {f"page {i}": out / x for i, x in enumerate(first_on_page(memory, lab)[: a.first], 1)}
        members |= {x: own_out / f"{lab}-r{r}-{x}" for x in arms if (own_out / f"{lab}-r{r}-{x}").exists()}
        for member, project in members.items():
            start, best = handed_in(project / "handed_in")
            if member == "page 1":
                jobs.append(((lab, r), "today", project, start, tables))
            jobs += [
                ((lab, r), member, project, best, tables),
                ((lab, r), member + " all", project, best, more),
            ]
    print(f"{len(jobs)} trainings", flush=True)
    with ThreadPoolExecutor(a.parallel) as pool:
        found = pool.map(lambda j: predictions(j[2], j[3], j[4]), jobs)
        got = {(j[0], j[1]): x for j, x in zip(jobs, found)}

    def error(place: tuple[str, int], members: list[str], part: str) -> float:
        tables = [t for m in members if (t := got.get((place, m))) is not None]
        if not tables:
            return float("nan")
        combine = np.median if a.median else np.mean
        guess = combine([t["predicted"].clip(0) for t in tables], axis=0)
        off = (tables[0]["cycles_left"] - guess).abs()
        return float(off.groupby(tables[0]["cell"]).mean().filter(regex=f"^{part}/").mean())

    page = [f"page {i}" for i in (1, 2, 3)]
    ways = {
        "page 1": ["page 1"],
        "page 2": ["page 2"],
        "page 3": ["page 3"],
        "average of the page's three": page,
    }
    for own in arms:
        ways |= {
            own: [own],
            f"{own} + the page's three": [own, *page],
            f"{own} (3 parts) + page (3)": [own] * 3 + page,
        }
    ways |= {f"{k}, all data": [m + " all" for m in v] for k, v in list(ways.items())}
    table: dict[str, dict[tuple[str, int], float]] = {}
    for name, members in ways.items():
        table[name] = {x: 1 - error(x, members, "hidden") / error(x, ["today"], "hidden") for x in places}
        if any(m.split(" all")[0] in arms for m in members):
            table[name] = {x: g for x, g in table[name].items() if (x, arms[0]) in got}
    chosen = {x: min(page, key=lambda m: error(x, [m], "val")) for x in places}
    table["of the three, best on validation"] = {
        x: 1 - error(x, [m], "hidden") / error(x, ["today"], "hidden") for x, m in chosen.items()
    }
    with open(own_out / "blend.jsonl", "w", encoding="utf-8") as f:
        for name, gains in table.items():
            f.writelines(
                json.dumps({"way": name, "lab": lab, "round": r, "gain": round(g, 4)}) + "\n"
                for (lab, r), g in gains.items()
            )
    shared = [x for x in places if (x, arms[0]) in got]
    print("Lower hidden error than today's model, a gain below -100% counts as -100%.\n")
    print(f"| Way | {len(shared)} divisions with sessions | against {arms[0]} | better in | worst | XJTU |")
    print("|---|---|---|---|---|---|")
    for name, gains in table.items():
        g = {x: max(-1.0, v) if v == v else -1.0 for x, v in gains.items()}
        d = [g[x] - max(-1.0, table[arms[0]][x]) for x in shared]
        se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan")
        rest = [v for x, v in g.items() if x not in shared]
        cells = [f"{st.fmean(g[x] for x in shared):.1%}", f"{st.fmean(d):+.1%} (se {se:.1%})"]
        cells += [f"{sum(x > 0 for x in d)} of {len(d)}", f"{min(g[x] for x in shared):.0%}"]
        print(f"| {name} | " + " | ".join(cells) + f" | {f'{st.fmean(rest):.1%}' if rest else ''} |")


if __name__ == "__main__":
    main()
