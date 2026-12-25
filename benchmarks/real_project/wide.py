"""How good are the handed-in models, measured on many divisions of the batteries instead of one?

usage: wide.py OUT_DIR [--divisions 8] [--parallel 6]

One division has some 14 to 30 hidden batteries, and a few long-lived ones decide the result. So every handed-in project
is also trained on new divisions of the batteries of its own laboratory, the same ones for every arm, and its gain over
today's model is averaged. A gain below -100% counts as -100%, so that one runaway prediction does not decide everything.
Writes wide.jsonl and prints the table and the differences between the arms.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from batteries import split
from picks import fit, mean
from solve import handed_in

FIRST = 1000  # the number of the first new division: no session worked on these


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--divisions", type=int, default=8)
    p.add_argument("--parallel", type=int, default=6)
    a = p.parse_args()
    out = a.out.resolve()
    sessions = [json.loads(x) for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    path = out / "wide.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(r["lab"], r["round"], r["arm"], r["recipe"], r["division"]) for r in rows}
    tables = {}
    jobs = []
    for s in sessions:
        found = handed_in(out / f"{s['lab']}-r{s['round']}-{s['arm']}" / "handed_in")
        for d in [s["round"], *range(FIRST, FIRST + a.divisions)]:
            if (s["lab"], d) not in tables:
                tables[s["lab"], d] = split(s["lab"], d)
            for recipe, settings in zip(("start", "best"), found or ()):
                key = (s["lab"], s["round"], s["arm"], recipe, d)
                if key not in done:
                    jobs.append((dict(zip(("lab", "round", "arm", "recipe", "division"), key)), settings))
    print(f"{len(jobs)} trainings to do", flush=True)

    def work(job: tuple) -> dict:
        row, settings = job
        folder = out / f"{row['lab']}-r{row['round']}-{row['arm']}"
        errors = fit(folder, settings, tables[row["lab"], row["division"]])
        return {**row, "hidden": round(mean(errors, "hidden"), 3) if errors else None}

    with ThreadPoolExecutor(a.parallel) as pool, open(path, "a", encoding="utf-8") as f:
        for row in pool.map(work, jobs):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()

    error = {(r["lab"], r["round"], r["arm"], r["recipe"], r["division"]): r["hidden"] for r in rows}
    arms = list(dict.fromkeys(s["arm"] for s in sessions))
    places = sorted({(s["lab"], s["round"]) for s in sessions})
    # Today's model is the same for everybody. A session that broke it does not get to be compared with its own.
    today: dict[tuple[str, int], float] = {}
    for (lab, _, _, recipe, d), e in error.items():
        if recipe == "start" and e:
            today.setdefault((lab, d), []).append(e)  # type: ignore[attr-defined,arg-type]
    today = {k: st.median(v) for k, v in today.items()}  # type: ignore[arg-type]
    wide: dict[tuple[str, int, str], float] = {}
    print("| Lab | Round | " + " | ".join(f"{x}: own hidden, all divisions" for x in arms) + " |")
    print("|---" * (len(arms) + 2) + "|")
    for lab, round_ in places:
        cells = []
        for arm in arms:
            divisions = [round_, *range(FIRST, FIRST + a.divisions)]
            found = [error.get((lab, round_, arm, "best", d)) for d in divisions]
            gains = [max(-1.0, 1 - e / today[lab, d]) if e else -1.0 for e, d in zip(found, divisions)]
            wide[lab, round_, arm] = st.fmean(gains)
            cells.append(f"{gains[0]:.1%}, {st.fmean(gains):.1%}")
        print(f"| {lab} | {round_} | " + " | ".join(cells) + " |")
    print(
        "| **mean** | | "
        + " | ".join(f"{st.fmean(wide[(*x, arm)] for x in places):.1%}" for arm in arms)
        + " |"
    )
    for one, two in itertools.combinations(arms, 2):
        d = [wide[(*x, two)] - wide[(*x, one)] for x in places]
        se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan")
        won = sum(x > 0 for x in d)
        print(
            f"{two} against {one}: {st.fmean(d):+.1%}, standard error {se:.1%}, better in {won} of {len(d)}"
        )


if __name__ == "__main__":
    main()
