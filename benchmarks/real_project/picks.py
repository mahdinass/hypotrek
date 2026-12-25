"""How much better would the result have been if the session had picked another of the recipes that it tried?

usage: picks.py OUT_DIR [--parallel 6] [--folds 3]

Uses finished sessions and no Claude. Every recipe that a session tried is trained again with the project it handed in: on
the session's own division of the batteries, where the hidden ones show the truth, and on other divisions of the batteries
that the session was allowed to use. Writes picks.jsonl, one line for each training, and prints what each way to pick gives:

- handed in: the recipe that the session chose
- best on validation: the lowest error on the session's own validation batteries
- referee: the lowest error on average over its own and the other divisions, among all recipes or only the best five
- best possible: the lowest error on the hidden batteries. Nobody can pick like this; it shows the room there is.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics as st
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from batteries import split
from solve import handed_in

SEED = 200


def divide(tables: dict[str, pd.DataFrame], fold: int) -> dict[str, pd.DataFrame]:
    """Division 0 is the session's own. The others draw new validation batteries from all that it could use."""
    if fold == 0:
        return tables
    both = pd.concat([tables["train"], tables["val"]], ignore_index=True)
    cells = sorted(both["cell"].unique())
    r = np.random.default_rng([17, fold])
    held = r.choice(cells, tables["val"]["cell"].nunique(), replace=False)
    parts = []
    for cell in held:
        t = both[both["cell"] == cell]
        parts.append(t.iloc[: max(10, int(len(t) * r.uniform(0.2, 1)))] if cell.startswith("train") else t)
    return {"train": both[~both["cell"].isin(held)], "val": pd.concat(parts), "hidden": tables["hidden"]}


def predictions(folder: Path, settings: dict, tables: dict[str, pd.DataFrame]) -> pd.DataFrame | None:
    """What a recipe predicts for the validation and hidden batteries, or None if it can no longer be trained."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp) / "project"
        shutil.copytree(folder / "handed_in", work, ignore=shutil.ignore_patterns("runs", "predictions.csv"))
        (work / "data").mkdir(exist_ok=True)
        for part in ("train", "val"):
            tables[part].to_csv(work / "data" / f"{part}.csv", index=False)
        both = pd.concat(
            [tables[p].assign(cell=p + "/" + tables[p]["cell"]) for p in ("val", "hidden")], ignore_index=True
        )
        both.drop(columns="cycles_left").to_csv(work / "new.csv", index=False)
        (work / "recipe.json").write_text(json.dumps(settings), encoding="utf-8")
        command = [sys.executable, "train.py", "--recipe", "recipe.json", "--seed", str(SEED)]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        try:
            done = subprocess.run(
                [*command, "--predict", "new.csv"], cwd=work, env=env, capture_output=True, timeout=900
            )
            p = pd.read_csv(work / "predictions.csv")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
        both = both.merge(p, on=["cell", "cycle"], how="left")
        return None if done.returncode or both["predicted"].isna().any() else both


def fit(folder: Path, settings: dict, tables: dict[str, pd.DataFrame]) -> dict | None:
    """The error of every single battery, or None if this recipe can no longer be trained."""
    p = predictions(folder, settings, tables)
    if p is None:
        return None
    off = (p["cycles_left"] - p["predicted"]).abs()
    return {k: round(float(x), 3) for k, x in off.groupby(p["cell"]).mean().items()}


def recipes_of(folder: Path) -> tuple[list[dict], list[float]]:
    """Every recipe that the session trained, the start and best ones first, with the error that it saw (mean over seeds)."""
    start, best = handed_in(folder / "handed_in")
    log = folder / "handed_in" / "runs" / "log.jsonl"
    seen: list[tuple[dict, list[float]]] = [(start, []), (best, [])]
    for line in log.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        r = {**start, **x.get("recipe", {})}
        found = next((s for s in seen if s[0] == r), None)
        if found is None:
            seen.append(found := (r, []))
        if isinstance(x.get("val_error"), (int, float)):
            found[1].append(x["val_error"])
    return [r for r, _ in seen], [st.fmean(e) if e else float("nan") for _, e in seen]


def mean(errors: dict, part: str) -> float:
    return st.fmean(x for k, x in errors.items() if k.startswith(part + "/"))


def summary(rows: list[dict], folds: int) -> str:
    sessions: dict[str, dict[int, dict[int, dict]]] = {}
    logged = {}
    for r in rows:
        logged[r["session"], r["recipe"]] = r["logged"]
        if r["errors"]:
            sessions.setdefault(r["session"], {}).setdefault(r["recipe"], {})[r["fold"]] = r["errors"]
    names = ["handed in", "best on validation", "referee, best five", "referee, all", "best possible"]
    lines = ["| Session | Recipes | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    gains: dict[str, list[float]] = {n: [] for n in names}
    used = []
    for name, tried in sessions.items():
        whole = {i: f for i, f in tried.items() if len(f) == folds + 1}
        if 0 not in whole or 1 not in whole:
            continue
        used.append(name)
        hidden = {i: mean(f[0], "hidden") for i, f in whole.items()}
        val = {i: mean(f[0], "val") for i, f in whole.items()}
        # Every division counts the same, so an error is seen as a share of what today's recipe gives there.
        fair = {
            i: st.fmean(mean(f[k], "val") / mean(whole[0][k], "val") for k in range(folds + 1))
            for i, f in whole.items()
        }
        five = sorted(val, key=val.get)[:5]
        pick = dict(
            zip(
                names,
                (
                    1,
                    min(val, key=val.get),
                    min(five, key=fair.get),
                    min(fair, key=fair.get),
                    min(hidden, key=hidden.get),
                ),
            )
        )
        for n in names:
            gains[n].append(1 - hidden[pick[n]] / hidden[0])
        lines.append(f"| {name} | {len(whole)} | " + " | ".join(f"{gains[n][-1]:.1%}" for n in names) + " |")
        drift = [abs(val[i] / logged[name, i] - 1) for i in whole if logged.get((name, i))]
        lines[-1] += (
            f" <!-- own error against the logged one: median {st.median(drift):.1%} -->" if drift else ""
        )
    for arm in ("", "plain", "hypotrek"):
        at = [i for i, name in enumerate(used) if name.endswith(arm)]
        if at:
            means = " | ".join(f"{st.fmean(gains[n][i] for i in at):.1%}" for n in names)
            lines.append(f"| **{arm or 'all'}** | {len(at)} sessions | {means} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--parallel", type=int, default=6)
    p.add_argument("--folds", type=int, default=3)
    a = p.parse_args()
    out = a.out.resolve()
    path = out / "picks.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    done = {(r["session"], r["recipe"], r["fold"]) for r in rows}
    jobs = []
    for line in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines():
        s = json.loads(line)
        name = f"{s['lab']}-r{s['round']}-{s['arm']}"
        tables = split(s["lab"], s["round"])
        recipes, logged = recipes_of(out / name)
        for fold in range(a.folds + 1):
            divided = divide(tables, fold)
            for i, r in enumerate(recipes):
                if (name, i, fold) not in done:
                    e = None if np.isnan(logged[i]) else round(logged[i], 3)
                    row = {"session": name, "recipe": i, "fold": fold, "logged": e, "settings": r}
                    jobs.append((row, out / name, divided))
    print(f"{len(jobs)} trainings to do", flush=True)

    def work(job: tuple) -> dict:
        row, folder, divided = job
        return {**row, "errors": fit(folder, row["settings"], divided)}

    with ThreadPoolExecutor(a.parallel) as pool, open(path, "a", encoding="utf-8") as f:
        for n, row in enumerate(pool.map(work, jobs), 1):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if n % 100 == 0:
                print(n, flush=True)
    print(summary(rows, a.folds))


if __name__ == "__main__":
    main()
