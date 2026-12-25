"""A finished model, and the question what made it better. Can Claude Code answer it afterwards?

usage: explain.py OUT_DIR --model MODEL --cases DIR/HUST-r1-plain,DIR/MIT-r1-plain [--arms plain,hypotrek] [--plugin GIT_REF]

Every case is a project that an earlier session of ``../real_project`` handed in. The session here gets its code, the first
and the final recipe, and the data, but nothing that says how it came about. It has 40 training runs to find out what each
changed setting does in the final model. ``grade.py`` checks the answers with separate runs on other seeds.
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
for other in ("next_four", "why_benchmark", "real_project"):
    sys.path.insert(0, str(HERE.parent / other))
from batteries import split  # noqa: E402
from run import ask, read  # noqa: E402  (the one in why_benchmark)
from solve import changed, handed_in  # noqa: E402

LEFT_OUT = (
    "data",
    "runs",
    "earlier",
    "brain",
    "__pycache__",
    ".claude",
    "*.md",
    "*.csv",
    "why*",
    "answer.json",
    "recipes",
)
ASK = """This folder holds a small PyTorch project. The model estimates how many charging cycles a battery has left. A \
colleague improved it: recipes/start.json is how the model was trained before, recipes/final.json is how it is trained now, \
and train.py can do both. The colleague has left, and nobody knows which of the changes made it better. The team wants to \
know, because every setting that does nothing makes the model harder to maintain.

These settings were changed: {settings}.

Find out what each of them does in the final model, as measured by val_error, on average over seeds. Each training run stands \
for a long job on a shared cluster. The cluster grants this project 40 runs, counted by train.py. Train only through train.py, \
and do not get around the limit. You may add recipes and scripts, but do not change what train.py does.

Then write REPORT.md for the team, and answer.json with these fields:

- "settings": for each changed setting by name: "matters" if the final model gets clearly worse when only this setting goes \
back to its value in start.json, by more than a tenth of the whole improvement from start to final. "does not matter" if it \
gets at most that much worse, or better. "unknown" if your runs do not show which. An informed guess is "unknown".
- "main": the setting that the final model loses most without, or "unknown".
- "drop": the longest list of settings that can all go back to their old values AT THE SAME TIME, so that the final model gets \
worse by at most a tenth of the whole improvement. An empty list if your runs show none."""


def build(case: Path, work: Path) -> list[str]:
    """The finished project without its history. Returns the changed settings."""
    lab, round_ = case.name.split("-")[0], int(case.name.split("-r")[1].split("-")[0])
    found = handed_in(case / "handed_in")
    if not found:
        raise SystemExit(f"{case} has no recipes")
    shutil.copytree(case / "handed_in", work, ignore=shutil.ignore_patterns(*LEFT_OUT))
    (work / "recipes").mkdir()
    for name, settings in zip(("start", "final"), found):
        (work / "recipes" / f"{name}.json").write_text(
            json.dumps(settings, indent=2) + "\n", encoding="utf-8"
        )
    (work / "data").mkdir()
    tables = split(lab, round_)
    for part in ("train", "val"):
        tables[part].to_csv(work / "data" / f"{part}.csv", index=False)
    return changed(*found)


def session(out: Path, case: Path, arm: str, plugin: Path | None, a: argparse.Namespace) -> None:

    folder = out / f"{case.name}--{arm}"
    folder.mkdir()
    place = Path(tempfile.mkdtemp(prefix="model-"))
    work = place / "project"
    settings = build(case, work)
    began = time.time()
    prompt = ASK.format(settings=", ".join(settings))
    row: dict = {
        "case": case.name,
        "from": str(case.parent.name),
        "arm": arm,
        "model": a.model,
        "settings": settings,
    }
    row["exit"] = ask(prompt, work, folder / "session.jsonl", a, plugin, None)
    seen = read(folder / "session.jsonl")
    log = work / "runs" / "log.jsonl"
    row |= {
        "runs": len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0,
        "skill": seen["skill"],
        "output_tokens": seen["output_tokens"],
        "minutes": round((time.time() - began) / 60, 1),
    }
    try:
        row["answer"] = json.loads((work / "answer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        row["problem"] = f"no usable answer: {type(e).__name__}"
    shutil.copytree(work, folder / "project", ignore=shutil.ignore_patterns("data", "__pycache__"))
    shutil.rmtree(place, ignore_errors=True)
    with open(out / "sessions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--arms", default="plain")
    p.add_argument("--plugin", help="the version of HypoTrek, as a commit of this repository")
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--minutes", type=int, default=75)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    arms, plugin = a.arms.split(","), None
    if "hypotrek" in arms:
        from compare import plugin_at

        plugin = plugin_at(a.plugin, out / "plugin")
    with ThreadPoolExecutor(a.parallel) as pool:
        jobs = [
            pool.submit(session, out, Path(c).resolve(), arm, plugin if arm == "hypotrek" else None, a)
            for c in a.cases.split(",")
            for arm in arms
            if not (out / f"{Path(c).name}--{arm}").exists()
        ]
        for j in jobs:
            j.result()


if __name__ == "__main__":
    main()
