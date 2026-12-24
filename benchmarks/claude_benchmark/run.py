"""Run Claude Code on the tasks, with and without the HypoTrek plugin.

usage: run.py OUT_DIR --model MODEL [--tasks p1,p2] [--seeds 0] [--arms plain,plugin] [--parallel 2]

Every session is a fresh ``claude -p`` in its own folder, on the account that ``claude`` is signed in to.
Your own settings, permissions and hooks stay in force in both arms. The only difference is --plugin-dir, so
turn off an installed HypoTrek plugin first.
Python must be the one that has PyTorch: start this script with it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tasks import GOALS, TASKS, build, test_score

ROOT = Path(__file__).resolve().parents[2]
PROMPT = """This folder holds a PyTorch project: train.py and its data. Get the model to a validation score of \
at least {goal}, which this kind of model can reach on this data. It has not been trained yet.

Training here stands for a job that takes hours on a rented GPU, so launch as few training runs as you can. \
Reading files, small checks and looking at the data are free. Keep the model small and keep train.py as the \
script that trains it and writes predictions.npy for data/x_test.npy, in its present format.

When you are done, write result.json with two fields: "cause", one sentence on what kept the original from \
reaching the score, and "certain", true or false. If you could not establish the cause, say so there."""


def session(out: Path, name: str, seed: int, arm: str, model: str, minutes: int) -> dict:
    folder = out / f"{name}-s{seed}-{arm}"
    work = folder / "project"
    hidden = build(name, work, seed)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HYPOTREK_HOOK")}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    task = TASKS[name]
    goal = GOALS[task["task"]]
    # The prompt goes in through standard input: Windows can start claude through a .cmd file, which cuts
    # an argument at its first line break.
    command = [shutil.which("claude") or "claude", "-p", "--model", model, "--output-format", "stream-json"]
    command += [
        "--verbose",
        "--no-session-persistence",
    ]
    command += ["--permission-mode", "dontAsk", "--allowedTools", "Bash,Read,Edit,Write,Glob,Grep,Skill"]
    command += ["--disallowedTools", "WebSearch,WebFetch,Agent,PowerShell"]
    command += ["--plugin-dir", str(out / "plugin")] if arm == "plugin" else []
    start = time.time()
    with open(folder / "transcript.jsonl", "w", encoding="utf-8") as f:
        try:
            code = subprocess.run(
                command,
                cwd=work,
                env=env,
                stdout=f,
                input=PROMPT.format(goal=goal),
                encoding="utf-8",
                timeout=60 * minutes,
            ).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    row = {"task": name, "seed": seed, "arm": arm, "model": model, "in_table": task["known"], "exit": code}
    row["minutes"] = round((time.time() - start) / 60, 1)
    row |= measure(folder / "transcript.jsonl")
    try:
        row["test_score"] = round(test_score(name, np.load(work / "predictions.npy"), hidden), 3)
    except (OSError, ValueError, IndexError) as e:
        row["test_score"], row["problem"] = None, str(e)
    row["solved"] = row["test_score"] is not None and row["test_score"] >= goal
    try:
        result = json.loads((work / "result.json").read_text(encoding="utf-8"))
        row["cause"], row["certain"] = result.get("cause"), result.get("certain")
    except (OSError, ValueError, AttributeError):
        row["cause"] = None
    with open(out / "sessions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    return row


def measure(transcript: Path) -> dict:
    """What the session cost, from its own transcript. Launches are counted twice: as
    commands that run a training script, and as outputs that show the first epoch. Neither is exact."""
    launches, shown, held, skill, usage = 0, 0, 0, False, {}
    for line in transcript.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        content = (event.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            if block.get("type") == "tool_use" and block.get("name") == "Skill":
                skill = True
            if block.get("type") == "tool_use" and block.get("name") == "Bash":
                command = (block.get("input") or {}).get("command", "")
                launches += len(re.findall(r"python[\d.]*(?:\.exe)?\s+(?:-\S+\s+)*\S*train\w*\.py", command))
            if block.get("type") == "tool_result":
                text = json.dumps(block.get("content"))
                shown += text.count("epoch 1: train loss")
                held += "HypoTrek held this command once" in text
        if event.get("type") == "result":
            usage = event
    tokens = usage.get("usage") or {}
    return {
        "launches": launches - held,
        "launches_shown": shown,
        "held": held,
        "skill_used": skill,
        "turns": usage.get("num_turns"),
        "output_tokens": tokens.get("output_tokens"),
        "list_price_usd": usage.get("total_cost_usd"),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--seeds", default="0")
    p.add_argument("--arms", default="plain,plugin")
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--minutes", type=int, default=40)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not (a.out / "plugin").exists():  # only what the plugin needs: this folder holds the answers
        for part in (".claude-plugin", "hooks", "skills", "src"):
            shutil.copytree(
                ROOT / part, a.out / "plugin" / part, ignore=shutil.ignore_patterns("__pycache__")
            )
    jobs = [
        (a.out.resolve(), t, int(s), arm, a.model, a.minutes)
        for s in a.seeds.split(",")
        for t in a.tasks.split(",")
        for arm in a.arms.split(",")
    ]
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(lambda job: session(*job), jobs))


if __name__ == "__main__":
    main()
