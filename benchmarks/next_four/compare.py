"""Does an addition to the plugin help Claude Code? One suite for every idea.

usage: compare.py OUT_DIR --suite how --model MODEL --arms before=REF,after=REF,plain [--rounds 0] [--tasks h1,h2]

An arm is ``plain`` (no plugin) or NAME=GIT_REF: the plugin as it was at that commit of this repository. Every session
is a fresh ``claude -p`` in its own folder, on the account that ``claude`` is signed in to, exactly as in
``../why_benchmark``. Python must be the one that has PyTorch: start this script with it.
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GRADING = threading.Lock()
sys.path[:0] = [str(HERE), str(HERE.parent / "why_benchmark")]

from run import ask, read  # noqa: E402  (the one in why_benchmark)


def plugin_at(ref: str, folder: Path) -> Path:
    """Only what the plugin needs: the rest of the repository holds the answers."""
    if not folder.exists():
        parts = [".claude-plugin", "hooks", "skills", "src"]
        command = ["git", "-C", str(ROOT), "archive", "--format=zip", ref, *parts]
        packed = subprocess.run(command, check=True, capture_output=True).stdout
        zipfile.ZipFile(io.BytesIO(packed)).extractall(folder)
    return folder


def session(out: Path, suite, name: str, round_: int, arm: str, plugin: Path | None, a) -> None:
    folder = out / f"{name}-r{round_}-{arm}"
    work = folder / "project"
    suite.build(name, round_, work)
    start = time.time()
    row: dict = {"suite": a.suite, "task": name, "round": round_, "arm": arm, "model": a.model}
    first_prompt, second_prompt = suite.prompts(name, round_)
    row["exit"] = [ask(first_prompt, work, folder / "first.jsonl", a, plugin, None)]
    first = read(folder / "first.jsonl")
    before = suite.recorded(work)  # what the session had before it knew the question
    row |= {k: first[k] for k in ("skill", "held")}
    tokens = first["output_tokens"]
    if second_prompt and first["session"]:
        shutil.rmtree(work / "data", ignore_errors=True)
        row["exit"].append(ask(second_prompt, work, folder / "second.jsonl", a, plugin, first["session"]))
        tokens += read(folder / "second.jsonl")["output_tokens"]
    try:
        answer = json.loads((work / "answer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        answer, row["problem"] = None, f"no usable answer: {type(e).__name__}"
    with GRADING:  # grading can train models, and PyTorch has one source of luck for all threads
        row |= suite.grade(name, round_, answer, before, work)
    row |= {"output_tokens": tokens, "minutes": round((time.time() - start) / 60, 1)}
    with open(out / "sessions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def summary(out: Path) -> str:
    rows = [json.loads(x) for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    keys = [
        k
        for k in (
            "asked",
            "backed",
            "right",
            "wrong",
            "unknown",
            "rescued",
            "found",
            "useless_kept",
            "gain",
            "runs",
            "output_tokens",
            "minutes",
        )
        if k in rows[0]
    ]
    lines = ["| Arm | Sessions | " + " | ".join(keys) + " |", "|---" * (len(keys) + 2) + "|"]
    for arm in dict.fromkeys(r["arm"] for r in rows):
        mine = [r for r in rows if r["arm"] == arm]
        lines.append(
            f"| {arm} | {len(mine)} | " + " | ".join(f"{sum(r[k] for r in mine):g}" for k in keys) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--suite", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--tasks")
    p.add_argument("--rounds", default="0")
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--minutes", type=int, default=40)
    a = p.parse_args()
    suite = importlib.import_module(f"suite_{a.suite}")
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    arms = {}
    for arm in a.arms.split(","):
        name, _, ref = arm.partition("=")
        arms[name] = plugin_at(ref, out / f"plugin-{name}") if ref else None
    jobs = [
        (out, suite, t, int(r), arm, plugin, a)
        for r in a.rounds.split(",")
        for t in (a.tasks.split(",") if a.tasks else suite.TASKS)
        for arm, plugin in arms.items()
    ]
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(lambda job: session(*job), jobs))
    print(summary(out))


if __name__ == "__main__":
    main()
