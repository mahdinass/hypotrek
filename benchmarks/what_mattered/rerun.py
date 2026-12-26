"""Train the finished models again, whole and without some of their changes, and keep what they predict for every battery.

usage: rerun.py CASES_DIR OUT_DIR [--seeds 10] [--pairs 5] [--parallel 4]

CASES_DIR holds a folder per model with train.py, start.json, final.json and groups.json (the groups of changes that were undone
together before). The seeds are the ones that grade.py used, 5000 and on, so its errors show whether the rerun is the same.
The predictions cover the validation batteries and as many batteries that no session ever saw. No Claude is involved.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import grade  # noqa: E402  (the one here, which also puts real_project on the path)
from batteries import split  # noqa: E402
from solve import changed  # noqa: E402


def one(case: Path, tables: Path, recipe: dict, seed: int, to: Path) -> str:
    if to.exists():
        return ""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        shutil.copytree(
            case, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("runs", "data", "*.csv")
        )
        shutil.copytree(tables, work / "data")
        (work / "r.json").write_text(json.dumps(recipe), encoding="utf-8")
        command = [sys.executable, "train.py", "--recipe", "r.json", "--seed", str(seed)]
        env = os.environ | {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        done = subprocess.run(
            [*command, "--predict", "data/both.csv"], cwd=work, env=env, capture_output=True, text=True
        )
        if done.returncode or not (work / "predictions.csv").exists():
            return f"{to.stem}: {done.stderr[-300:]}"
        row = json.loads((work / "runs" / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        predicted = pd.read_csv(work / "predictions.csv")["predicted"].to_numpy(np.float32)
        part = to.with_suffix(".part.npz")
        np.savez(part, predicted=predicted, val_error=row["val_error"])
        part.replace(to)
    return ""


def take(source: Path, cases: Path) -> None:
    """The project that a session handed in, without its data, history and notes, in the form that is read here."""
    case = cases / source.name
    if case.exists():
        return
    grade.build(source, case)
    shutil.rmtree(case / "data")
    for name in ("start", "final"):
        (case / "recipes" / f"{name}.json").replace(case / f"{name}.json")
    (case / "recipes").rmdir()
    (case / "groups.json").write_text("[]", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cases", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--pairs", type=int, default=0, help="seeds for every pair of changes")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument(
        "--take", default="", help="finished projects to make cases of first: DIR/HUST-r2-plain,DIR/..."
    )
    p.add_argument("--only", default="", help="the models to train, such as TJU,MIT")
    a = p.parse_args()
    for source in filter(None, a.take.split(",")):
        take(Path(source).resolve(), a.cases.resolve())
    jobs = []
    for case in sorted(x for x in a.cases.resolve().iterdir() if x.is_dir()):
        lab, round_ = case.name.split("-")[0], int(case.name.split("-r")[1].split("-")[0])
        if a.only and lab not in a.only.split(","):
            continue
        start, final = (
            json.loads((case / f"{n}.json").read_text(encoding="utf-8")) for n in ("start", "final")
        )
        settings = changed(start, final)
        out = a.out.resolve() / case.name
        tables = out / "tables"
        tables.mkdir(parents=True, exist_ok=True)
        parts = split(lab, round_)
        for part in ("train", "val"):
            parts[part].to_csv(tables / f"{part}.csv", index=False)
        both = pd.concat([parts["val"], parts["hidden"]], ignore_index=True)
        both[["cell", "cycle", "cycles_left"]].to_csv(out / "truth.csv", index=False)
        both.drop(columns="cycles_left").to_csv(tables / "both.csv", index=False)
        groups = json.loads((case / "groups.json").read_text(encoding="utf-8"))
        sets = [((), a.seeds), *(((k,), a.seeds) for k in settings), (tuple(settings), a.seeds)]
        sets += [(tuple(sorted(g)), a.seeds) for g in groups]
        sets += [(x, a.pairs) for x in itertools.combinations(sorted(settings), 2)]
        names = {}
        for undone, seeds in sets:
            name = "+".join(undone) if 0 < len(undone) < len(settings) else "start" if undone else "final"
            names[name] = list(undone)
            for seed in range(grade.FIRST_SEED, grade.FIRST_SEED + seeds):
                recipe = grade.back(final, start, list(undone))
                jobs.append((case, tables, recipe, seed, out / f"{name}--{seed}.npz"))
        (out / "names.json").write_text(json.dumps(names, indent=1), encoding="utf-8")
    todo = [j for j in jobs if not j[-1].exists()]
    print(f"{len(todo)} of {len(jobs)} trainings to make", flush=True)
    with ThreadPoolExecutor(a.parallel) as pool:
        for i, problem in enumerate(pool.map(lambda j: one(*j), todo), 1):
            if problem or i % 50 == 0:
                print(i, problem, flush=True)
    for out in {j[-1].parent for j in jobs}:
        errors(out)


def errors(out: Path) -> None:
    """errors.csv: the mean absolute error of every run, averaged over the batteries, on both sets."""
    truth, rows = pd.read_csv(out / "truth.csv"), []
    part = truth["cell"].str.split("-").str[0]
    for file in sorted(out.glob("*--*.npz")):
        name, seed = file.stem.split("--")
        off = (truth["cycles_left"] - np.load(file)["predicted"]).abs().groupby([part, truth["cell"]]).mean()
        rows.append([name, seed, *(round(off[x].mean(), 2) for x in ("val", "hidden"))])
    pd.DataFrame(rows, columns=["undone", "seed", "val", "hidden"]).to_csv(out / "errors.csv", index=False)


if __name__ == "__main__":
    main()
