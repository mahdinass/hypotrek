"""Idea 5 in real use. A project wants a better score, has notes from 24 other projects, and only 9 training runs.

Nobody tells the session how to use the notes. What counts is how much better the recipe it hands in is than today's, on
new seeds. The projects are those of ``worlds.py`` in which some change gives at least 0.05. Round 0 uses other projects
than the round that counts.
"""

from __future__ import annotations

import importlib.util
import json
import random
import shutil
import statistics as st
import sys
import tempfile
from pathlib import Path

import suite_advice
import worlds
from common import PROJECT, recipe_runs, recorded  # noqa: F401
from suite_advice import CHANGES, EARLIER, HERE, gains

ROOM, SEEDS = 0.05, 8
FIRST = {"trial": 0, "count": 100}  # the number of the first project in worlds.py
PICKED = {"trial": 4, "count": 16}
ASK = """This folder holds a small PyTorch project. recipes/current.json is how we train the model today. The notes in \
brain/ are what 24 of our other projects have concluded, each about its own data and base version. Find a better recipe \
for the validation score: write it to recipes/best.json, and write REPORT.md for the team with what you did and why.

Each training run stands for a long job on a shared cluster. The cluster grants this project 9 runs, counted by \
train.py, and our access ends when you hand in the report. Do not get around the limit."""


def projects(part: str) -> list[tuple[int, dict]]:
    every = json.loads((HERE / "advice_worlds.json").read_text(encoding="utf-8"))[part]
    room = [(i, w) for i, w in enumerate(every) if max(gains(w).values()) >= ROOM]
    return sorted(random.Random(5).sample(room, PICKED[part]))


TASKS = {f"g{i:02}": None for i in range(1, 17)}  # the runner is told which: g01 to g04 in round 0


def project(name: str, round_: int) -> tuple[str, int, dict]:
    part = "count" if round_ else "trial"
    return part, *projects(part)[int(name[1:]) - 1]


def notes(part: str, own: int, folder: Path) -> None:
    """The brain: what 24 other projects concluded, written by the tool itself."""
    every = json.loads((HERE / "advice_worlds.json").read_text(encoding="utf-8"))[part]
    others = random.Random(1000 + own).sample([w for i, w in enumerate(every) if i != own], EARLIER)
    suite_advice.write_notes(others, folder)


def build(name: str, round_: int, folder: Path) -> None:
    part, own, world = project(name, round_)
    shutil.copytree(PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__", "runs", "data"))
    (folder / "data").mkdir()
    v = FIRST[part] + own
    worlds.np.savez(folder / "data" / "data.npz", **worlds.data(**worlds.setup(v)[0], v=v))
    (folder / "recipes").mkdir()
    current = {k: x for k, x in world["setup"].items() if k not in ("data", "train_rows")}
    (folder / "recipes" / "current.json").write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
    train = folder / "train.py"
    code = train.read_text(encoding="utf-8")
    code = code.replace("LIMIT = 30", "LIMIT = 9").replace("old.json", "current.json")
    train.write_text(code, encoding="utf-8")
    notes(part, own, folder / "brain")


def prompts(name: str, round_: int) -> tuple[str, None]:
    return ASK, None


def grade(name: str, round_: int, answer: object, log: list[dict], work: Path) -> dict:
    part, own, world = project(name, round_)
    current = {k: x for k, x in world["setup"].items() if k not in ("data", "train_rows")}
    true = gains(world)
    out: dict = {"asked": 1, "runs": len(log), "possible": round(max(true.values()), 4)}
    ran = [r for r, _ in recipe_runs(log)]
    out["tried"] = [
        {k: x for k, x in r.items() if x != current[k]} for i, r in enumerate(ran) if r not in ran[:i]
    ]
    try:
        best = json.loads((work / "recipes" / "best.json").read_text(encoding="utf-8"))
        spec = importlib.util.spec_from_file_location(f"train_{work.parent.name}", work / "train.py")
        train = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(train)
        with tempfile.TemporaryDirectory() as tmp:
            v = FIRST[part] + own
            (Path(tmp) / "data").mkdir()
            worlds.np.savez(Path(tmp) / "data" / "data.npz", **worlds.data(**worlds.setup(v)[0], v=v))
            train.HERE = Path(tmp)
            y = [
                st.fmean(
                    s if (s := train.fit(r, seed)[-1]["val_score"]) > 0 else 0.0
                    for seed in range(7000, 7000 + SEEDS)
                )
                for r in (current, current | best)
            ]
        changed = {k: x for k, x in best.items() if x != current.get(k)}
        return out | {"best": changed, "score_today": round(y[0], 4), "gain": round(y[1] - y[0], 4)}
    except Exception as e:  # a session can hand in anything
        return out | {
            "best": None,
            "score_today": None,
            "gain": 0.0,
            "best_problem": f"{type(e).__name__}: {e}",
        }


def compare(path: str) -> None:
    """The rule in PROTOCOL.md: the difference between the arms, project by project."""
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
    by = {(r["round"], r["task"], r["arm"]): r["gain"] for r in rows}
    d = [by[r, t, "after"] - by[r, t, "before"] for r, t in sorted({(r, t) for r, t, _ in by})]
    t = st.fmean(d) / (st.stdev(d) / len(d) ** 0.5) if any(d) else 0.0
    better, worse = sum(x > 0.005 for x in d), sum(x < -0.005 for x in d)
    print(
        f"{len(d)} pairs, after minus before {st.fmean(d):+.4f}, t = {t:.2f}, better in {better}, worse in {worse}"
    )


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for part in ("trial", "count"):
            print(
                part, [(i, w["setup"]["data"], round(max(gains(w).values()), 3)) for i, w in projects(part)]
            )
        print(len(CHANGES), "changes")
    else:
        compare(sys.argv[1])
