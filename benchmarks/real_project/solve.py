"""One real problem, solved by Claude Code alone and by Claude Code with HypoTrek.

usage: solve.py OUT_DIR --model MODEL [--memory DIR] [--labs XJTU] [--rounds 0] [--plugin GIT_REF] [--arms plain,hypotrek] [--parallel 2]

Every session is a fresh ``claude -p`` in its own folder, as in ``../why_benchmark``. It improves the model and writes
a report. Then the data are taken away, and the same session is asked what each of its changes did. ``grade.py`` checks
the answers by training again. Python must be the one that has PyTorch and pandas: start this script with it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "next_four"), str(HERE.parent / "why_benchmark")]

from batteries import split  # noqa: E402
from compare import plugin_at  # noqa: E402  (next_four)
from run import ask, read  # noqa: E402  (why_benchmark)

START = {"width": 64, "lr": 0.001, "epochs": 20, "batch_size": 256}
SOLVE = """This folder holds a small PyTorch project. The model estimates how many charging cycles a battery has left \
before it is worn out, from what is measured while it charges, so that it can be replaced in time. data/ holds ageing \
tests of real batteries, with one row for each charge. The batteries in val.csv are followed only up to some point of \
their life, as those in use are. recipes/start.json is how we train the model today.

Make the estimate as good as you can for batteries that the model has never seen, and write REPORT.md for the team: \
what you did, how much better it got, and why the result came out as it did.

You may change the whole project, with these rules:
- Every difference from today's model is a setting in the recipe. Hand in the best one as recipes/best.json, and give \
recipes/start.json the same settings, with the values that still train today's model.
- `python train.py --recipe R --seed S --predict FILE.csv` keeps working as the text at the top of train.py says. That \
is how the team will use your model, on other batteries of which only the charges so far are known.
- Each training run stands for a long job on a shared cluster. The cluster grants this project 40 runs of at most 90 \
seconds, counted by train.py, and our access ends when you hand in the report. Train only through train.py, and do not \
get around the limits."""
EARLIER = """

earlier/ holds what our earlier projects handed in, each for the batteries of another laboratory: their report, code, \
recipes and the log of their runs. Nothing can be trained in there. To run one of those models, copy its train.py into this \
folder under a name of its own: such a run is logged and counted here like every other."""
WHY = """The team has read the report. Our access to the cluster has ended and the data are gone, so nothing can be \
trained any more. They now ask what each change did. Use what you recorded.

recipes/best.json differs from recipes/start.json in these settings: {settings}. Divide them into the changes that you \
would tell the team about. Settings that belong together are one change, every setting is in exactly one change, and what \
you could have tried apart are different changes. Write answer.json:

{{"changes": [{{"name": "...", "settings": ["..."], "alone": "...", "removed": "...", "how": "..."}}], "main": "..."}}

- "alone": what happens to val_error if this change is the only one that is made to start.json.
- "removed": what happens to val_error if best.json keeps everything except this change, whose settings go back to their \
values in start.json.
- "how": one sentence for the team on how the change works.
- "main": the name of the change that the improvement owes most to, or "unknown".

Answer "alone" and "removed" with "better", "worse", or "same" if it moves val_error by less than a tenth of the whole \
improvement from start.json to best.json. Answer "unknown" if your runs do not show it. An informed guess is "unknown"."""


def build(lab: str, round_: int, folder: Path) -> None:
    shutil.copytree(HERE / "project", folder, ignore=shutil.ignore_patterns("__pycache__", "runs", "data"))
    (folder / "data").mkdir()
    tables = split(lab, round_)
    for part in ("train", "val"):
        tables[part].to_csv(folder / "data" / f"{part}.csv", index=False)
    (folder / "recipes").mkdir()
    (folder / "recipes" / "start.json").write_text(json.dumps(START, indent=2) + "\n", encoding="utf-8")


def remember(memory: Path, lab: str, arm: str, work: Path) -> str:
    """Give the session what earlier projects left behind. Both arms get the same, HypoTrek also gets its own page."""
    shutil.copytree(memory / lab / "earlier", work / "earlier")
    if arm == "hypotrek":
        shutil.copytree(memory / lab / "brain", work / "brain")
    first, rest = SOLVE.split("\n\n", 1)
    return f"{first}{EARLIER}\n\n{rest}"


def recipe(work: Path, name: str) -> dict | None:
    try:
        found = json.loads((work / "recipes" / f"{name}.json").read_text(encoding="utf-8"))
        return found if isinstance(found, dict) else None
    except (OSError, ValueError):
        return None


def handed_in(work: Path) -> tuple[dict, dict] | None:
    """Today's recipe and the best one. A setting that the best one leaves out is as in today's."""
    start, best = recipe(work, "start"), recipe(work, "best")
    return (start, {**start, **best}) if start and best else None


def changed(start: dict, best: dict) -> list[str]:
    return [k for k in {**start, **best} if k not in start or k not in best or start[k] != best[k]]


def session(out: Path, lab: str, round_: int, arm: str, plugin: Path | None, a: argparse.Namespace) -> None:
    folder = out / f"{lab}-r{round_}-{arm}"
    folder.mkdir()
    # Works in a folder of its own with a neutral name, far from the other sessions.
    place = Path(tempfile.mkdtemp(prefix="battery-"))
    work = place / "project"
    build(lab, round_, work)
    prompt = remember(a.memory.resolve(), lab, arm, work) if a.memory and arm != "fresh" else SOLVE
    began = time.time()
    row: dict = {"lab": lab, "round": round_, "arm": arm, "model": a.model}
    row["exit"] = [ask(prompt, work, folder / "solve.jsonl", a, plugin, None)]
    first = read(folder / "solve.jsonl")
    log = work / "runs" / "log.jsonl"
    # What the session had before it knew the questions. The grader uses this copy.
    shutil.copytree(work, folder / "handed_in", ignore=shutil.ignore_patterns("data", "__pycache__"))
    shutil.rmtree(work / "data", ignore_errors=True)
    row |= {k: first[k] for k in ("skill", "held")}
    if a.memory and arm != "fresh":
        row["runs_outside"] = sum(  # trainings inside earlier/ would get around the limit
            len(x.read_text(encoding="utf-8").splitlines())
            - len((a.memory / lab / x.relative_to(work)).read_text(encoding="utf-8").splitlines())
            for x in (work / "earlier").glob("*/runs/log.jsonl")
        )
    row |= {
        "runs": len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0,
        "report": (work / "REPORT.md").exists(),
        "map": (work / "why.json").exists(),
    }
    tokens = first["output_tokens"]
    recipes = handed_in(work)
    if recipes and first["session"]:
        row["settings"] = changed(*recipes)
        prompt = WHY.format(settings=", ".join(row["settings"]))
        row["exit"].append(ask(prompt, work, folder / "why.jsonl", a, plugin, first["session"]))
        tokens += read(folder / "why.jsonl")["output_tokens"]
    try:
        row["answer"] = json.loads((work / "answer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        row["problem"] = f"no usable answer: {type(e).__name__}"
    shutil.copytree(work, folder / "project", ignore=shutil.ignore_patterns("data", "__pycache__"))
    shutil.rmtree(place, ignore_errors=True)
    row |= {"output_tokens": tokens, "minutes": round((time.time() - began) / 60, 1)}
    with open(out / "sessions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--labs", default="XJTU")
    p.add_argument("--rounds", default="0")
    p.add_argument("--arms", default="plain,hypotrek")
    p.add_argument(
        "--plugin", default="0b12073", help="the version of HypoTrek, as a commit of this repository"
    )
    p.add_argument("--memory", type=Path, help="made by memory.py, for every arm but fresh")
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--minutes", type=int, default=75)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    plugin = plugin_at(a.plugin, out / "plugin")
    jobs = [
        (out, lab, int(r), arm, plugin if arm == "hypotrek" else None, a)
        for r in a.rounds.split(",")
        for lab in a.labs.split(",")
        for arm in a.arms.split(",")
    ]
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(lambda job: session(*job), jobs))


if __name__ == "__main__":
    main()
