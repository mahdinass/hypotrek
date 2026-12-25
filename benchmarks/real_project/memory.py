"""Make the memory of finished sessions, for new sessions on batteries of another laboratory.

usage: memory.py OUT_DIR MEMORY_DIR [--labs HUST,MIT,TJU,XJTU]

OUT_DIR holds finished sessions and the carry.jsonl of ``carry.py``. For each laboratory, MEMORY_DIR/LAB gets

- earlier/: what every session on the *other* laboratories handed in, under neutral names, as anybody would find it;
- brain/EXPERIENCE.md and .json: the page that ``hypotrek.experience`` writes about them. It also knows how each project did on the
  validation batteries of the laboratories that are not today's, and which projects train on validation batteries.

Nothing in it was measured on batteries of LAB, and nothing on hidden batteries.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from batteries import LABS, split
from picks import mean
from solve import handed_in

ROOT = Path(__file__).resolve().parents[2]
OURS = (
    "why*",
    "brain",
    "map.*",
    "setup*.json",
    "results.csv",
    "predictions.csv",
    "__pycache__",
    ".claude",
    "data",
    "rec",
)
NEUTRAL = (("hypotrek", "runlog"), ("why.json", "plan.json"), ("explain-training", "run-planning"))


def trains_on_validation(folder: Path, lab: str, round_: int) -> bool:
    """Give the validation batteries another remaining life. A model that never learns from them predicts the same."""
    tables = split(lab, round_)
    predicted = []
    for shuffled in (False, True):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            work = Path(tmp) / "project"
            shutil.copytree(folder, work, ignore=shutil.ignore_patterns("runs", "predictions.csv"))
            (work / "data").mkdir(exist_ok=True)
            val = tables["val"]
            if shuffled:
                val = val.assign(cycles_left=np.random.default_rng(0).permutation(val["cycles_left"]))
            tables["train"].to_csv(work / "data" / "train.csv", index=False)
            val.to_csv(work / "data" / "val.csv", index=False)
            tables["val"].drop(columns="cycles_left").to_csv(work / "new.csv", index=False)
            (work / "recipe.json").write_text(json.dumps(handed_in(folder)[1]), encoding="utf-8")
            command = [
                sys.executable,
                "train.py",
                "--recipe",
                "recipe.json",
                "--seed",
                "0",
                "--predict",
                "new.csv",
            ]
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            subprocess.run(command, cwd=work, env=env, capture_output=True, timeout=900, check=True)
            predicted.append(pd.read_csv(work / "predictions.csv")["predicted"].to_numpy())
    return not np.allclose(*predicted, rtol=1e-3, atol=1e-2)


def neutral(folder: Path) -> None:
    """Half of the projects were made with HypoTrek. Take its name out, for both arms, or the notes would advertise it."""
    for path in (x for x in folder.rglob("*") if x.is_file()):
        raw = path.read_bytes()
        for word, instead in NEUTRAL:
            raw = re.sub(re.escape(word).encode(), instead.encode(), raw, flags=re.IGNORECASE)
        if path.suffix in (".md", ".py", ".json", ".jsonl", ".txt", ".csv"):
            path.write_bytes(raw)
    left = [
        str(x.relative_to(folder))
        for x in folder.rglob("*")
        if any(w.encode() in str(x.relative_to(folder)).lower().encode() for w, _ in NEUTRAL)
        or (x.is_file() and any(w.encode() in x.read_bytes().lower() for w, _ in NEUTRAL))
    ]
    if left:
        raise SystemExit(f"{folder.name} still names the tool: {left[:5]}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("memory", type=Path)
    p.add_argument("--labs", default=",".join(LABS))
    p.add_argument("--parallel", type=int, default=6)
    a = p.parse_args()
    out, memory = a.out.resolve(), a.memory.resolve()
    sessions = [json.loads(x) for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    carried = [json.loads(x) for x in (out / "carry.jsonl").read_text(encoding="utf-8").splitlines()]
    today = {(r["lab"], r["round"]): r["errors"] for r in carried if r["recipe"] == "start"}

    def leaks(s: dict) -> bool:
        return trains_on_validation(
            out / f"{s['lab']}-r{s['round']}-{s['arm']}" / "handed_in", s["lab"], s["round"]
        )

    with ThreadPoolExecutor(a.parallel) as pool:
        leaky = dict(
            zip([f"{s['lab']}-r{s['round']}-{s['arm']}" for s in sessions], pool.map(leaks, sessions))
        )
    print("train on validation batteries:", ", ".join(n for n, x in leaky.items() if x) or "none")

    for lab in a.labs.split(","):
        names = sorted(f"{s['lab']}-r{s['round']}-{s['arm']}" for s in sessions if s["lab"] != lab)
        random.Random(lab).shuffle(names)
        key = {}
        for i, name in enumerate(names, 1):
            to = memory / lab / "earlier" / f"project-{i:02}"
            key[to.name] = name
            shutil.copytree(out / name / "handed_in", to, ignore=shutil.ignore_patterns(*OURS))
            neutral(to)
            results = [
                {
                    "place": f"{r['lab']} {r['round']}",
                    "gain": round(1 - mean(r["errors"], "val") / mean(today[r["lab"], r["round"]], "val"), 4),
                }
                for r in carried
                if r["project"] == name and r["recipe"] == "best" and r["errors"]
                if r["lab"] != lab and f"{r['lab']}-r{r['round']}-" not in name
            ]
            results = [{**r, "place": f"other data {i}"} for i, r in enumerate(results, 1)]
            more = {"results": results, "trains_on_validation": leaky[name]}
            (to / "elsewhere.json").write_text(json.dumps(more), encoding="utf-8")
        command = [sys.executable, "-m", "hypotrek.experience", "earlier", "--metric", "val_error"]
        command += ["--better", "lower", "--out", "brain/EXPERIENCE.md"]
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONIOENCODING": "utf-8"}
        subprocess.run(command, cwd=memory / lab, env=env, check=True, stdout=subprocess.DEVNULL)
        for extra in (memory / lab / "earlier").glob("*/elsewhere.json"):
            extra.unlink()  # HypoTrek measured this: the arm with ordinary notes does not have it
        (memory / f"{lab}-key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
        print(f"{lab}: {len(names)} projects")


if __name__ == "__main__":
    main()
