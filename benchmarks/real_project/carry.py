"""What is experience worth? The models that finished sessions handed in, trained on batteries of other laboratories.

usage: carry.py OUT_DIR [--parallel 8] [--without TJU-r2-plain,...]

Uses finished sessions and no Claude. Every handed-in project is trained on every division of the batteries. For each
laboratory the project is then chosen that does best on the validation batteries of the *other* laboratories, so it is what
somebody would start from who remembers those sessions and has not trained once on the new batteries. Its error on the
hidden batteries is compared with what the sessions reached there in 40 runs of their own. Writes carry.jsonl.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from batteries import split
from picks import fit, mean
from solve import handed_in


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument(
        "--without", default="", help="projects that nobody may start from: they train on validation"
    )
    a = p.parse_args()
    out = a.out.resolve()
    sessions = [json.loads(x) for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    places = sorted({(s["lab"], s["round"]) for s in sessions})
    projects = [f"{s['lab']}-r{s['round']}-{s['arm']}" for s in sessions]
    path = out / "carry.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(r["project"], r["recipe"], r["lab"], r["round"]) for r in rows}
    tables = {place: split(*place) for place in places}
    jobs = [
        ({"project": name, "recipe": recipe, "lab": lab, "round": round_}, settings)
        for name in projects
        for recipe, settings in zip(("start", "best"), handed_in(out / name / "handed_in"))
        for lab, round_ in places
        if recipe == "best" or name == f"{lab}-r{round_}-plain"  # today's model, once for each division
        if (name, recipe, lab, round_) not in done
    ]
    print(f"{len(jobs)} trainings to do", flush=True)

    def work(job: tuple) -> dict:
        row, settings = job
        return {**row, "errors": fit(out / row["project"], settings, tables[row["lab"], row["round"]])}

    with ThreadPoolExecutor(a.parallel) as pool, open(path, "a", encoding="utf-8") as f:
        for row in pool.map(work, jobs):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()

    today = {(r["lab"], r["round"]): r["errors"] for r in rows if r["recipe"] == "start"}
    best = {(r["project"], r["lab"], r["round"]): r["errors"] for r in rows if r["recipe"] == "best"}

    def gain(project: str, place: tuple[str, int], part: str) -> float:
        e = best[(project, *place)]
        return 1 - mean(e, part) / mean(today[place], part) if e else -1.0

    allowed = [x for x in projects if x not in a.without.split(",")]
    names = ["Claude alone", "with HypoTrek", "carried over, no run", "average project from other labs"]
    print(
        "| Lab | Round | " + " | ".join(names) + " | Carried over from |\n" + "|---" * (len(names) + 3) + "|"
    )
    columns: dict[str, list[float]] = {n: [] for n in names}
    for lab, round_ in places:
        others = [place for place in places if place[0] != lab]
        elsewhere = [x for x in allowed if not x.startswith(lab)]
        chosen = max(elsewhere, key=lambda x: st.fmean(gain(x, place, "val") for place in others))
        here = (lab, round_)
        found = [gain(f"{lab}-r{round_}-{arm}", here, "hidden") for arm in ("plain", "hypotrek")]
        found += [gain(chosen, here, "hidden"), st.fmean(gain(x, here, "hidden") for x in elsewhere)]
        for n, x in zip(names, found):
            columns[n].append(x)
        print(f"| {lab} | {round_} | " + " | ".join(f"{x:.1%}" for x in found) + f" | {chosen} |")
    print("| **all** | | " + " | ".join(f"{st.fmean(x):.1%}" for x in columns.values()) + " | |")
    for n in names[:2]:
        d = [c - x for c, x in zip(columns[names[2]], columns[n])]
        se = st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else float("nan")
        won = sum(x > 0 for x in d)
        print(
            f"carried over against {n}: {st.fmean(d):+.1%}, standard error {se:.1%}, better in {won} of {len(d)}"
        )


if __name__ == "__main__":
    main()
