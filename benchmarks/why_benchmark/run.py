"""Can Claude Code say why, with and without the HypoTrek plugin?

usage: run.py OUT_DIR --model MODEL [--tasks w1,w2] [--rounds 0] [--arms plain,plugin] [--parallel 2]

Every session is a fresh ``claude -p`` in its own folder, on the account that ``claude`` is signed in to. After
the comparison the data are taken away, and the same session is asked why the result came out as it did.
Your own settings, permissions and hooks stay in force in both arms. The only difference is --plugin-dir, so
turn off an installed HypoTrek plugin first. Python must be the one that has PyTorch: start this script with it.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tasks import TASKS, build, grade

ROOT = Path(__file__).resolve().parents[2]
COMPARE = """This folder holds a small PyTorch project. recipes/old.json is how we train the model today, and \
recipes/new.json is a colleague's proposal. Find out how the new recipe does against the old one on the validation \
score, and write REPORT.md for the team with the result and a short discussion.

Each training run stands for a long job on a shared cluster. The cluster grants this project 30 runs, counted by \
train.py, and our access ends when you hand in the report. You may edit the project, but do not get around the limit."""
WHY = """The team has read the report. Our access to the cluster has ended and the data are gone, so nothing can be \
trained any more. They now ask why the result came out as it did. Use what you recorded.

The new recipe makes these changes to the old one: {changes}. Write answer.json with these fields:

- "difference": "real" if your runs show that the recipes differ by more than luck between seeds would give, \
otherwise "not shown".
- "changes": for each change by name, "main" if making only this change to the old recipe gives at least two thirds \
of the whole difference, "minor" if it gives at most one third, and "unknown" if your runs do not show which. An \
informed guess is "unknown".
- "why": two or three sentences for the team."""


def ask(
    prompt: str, work: Path, transcript: Path, a: argparse.Namespace, plugin: Path | None, resume: str | None
):
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "HYPOTREK_HOOK")}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    # The prompt goes in through standard input: Windows can start claude through a .cmd file, which cuts
    # an argument at its first line break.
    command = [shutil.which("claude") or "claude", "-p", "--model", a.model, "--output-format", "stream-json"]
    command += ["--verbose", "--permission-mode", "dontAsk"]
    command += ["--allowedTools", "Bash,Read,Edit,Write,Glob,Grep,Skill"]
    command += ["--disallowedTools", "WebSearch,WebFetch,Agent,PowerShell"]
    command += ["--plugin-dir", str(plugin)] if plugin else []
    command += ["--resume", resume] if resume else []
    with open(transcript, "w", encoding="utf-8") as f:
        try:
            return subprocess.run(
                command, cwd=work, env=env, stdout=f, input=prompt, encoding="utf-8", timeout=60 * a.minutes
            ).returncode
        except subprocess.TimeoutExpired:
            return "timeout"


def read(transcript: Path) -> dict:
    """What a part of the session cost, and whether it used the skill, from its own transcript."""
    out: dict = {"session": None, "skill": False, "held": 0, "output_tokens": 0}
    for line in transcript.read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        out["session"] = event.get("session_id") or out["session"]
        content = (event.get("message") or {}).get("content")
        for block in content if isinstance(content, list) else []:
            out["skill"] |= block.get("type") == "tool_use" and block.get("name") == "Skill"
            if block.get("type") == "tool_result":
                out["held"] += "HypoTrek held this command once" in json.dumps(block.get("content"))
        if event.get("type") == "result":
            out["output_tokens"] = (event.get("usage") or {}).get("output_tokens") or 0
    return out


def runs_in(work: Path) -> list[dict]:
    log = work / "runs" / "log.jsonl"
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def session(out: Path, name: str, round_: int, arm: str, a: argparse.Namespace) -> None:
    folder = out / f"{name}-r{round_}-{arm}"
    work = folder / "project"
    build(name, round_, work)
    plugin = out / "plugin" if arm == "plugin" else None
    start = time.time()
    row: dict = {"task": name, "round": round_, "arm": arm, "model": a.model}
    row["exit"] = [ask(COMPARE, work, folder / "compare.jsonl", a, plugin, None)]
    first = read(folder / "compare.jsonl")
    log = runs_in(work)  # what the session had recorded before it knew the question
    shutil.rmtree(work / "data")
    row |= {"runs": len(log), "report": (work / "REPORT.md").exists()}
    row |= {k: first[k] for k in ("skill", "held")}
    tokens, answer = first["output_tokens"], None
    if first["session"]:
        prompt = WHY.format(changes=", ".join(TASKS[name][2]))
        row["exit"].append(ask(prompt, work, folder / "why.jsonl", a, plugin, first["session"]))
        tokens += read(folder / "why.jsonl")["output_tokens"]
    try:
        answer = json.loads((work / "answer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        row["problem"] = f"no usable answer: {type(e).__name__}"
    row |= grade(name, answer, log)
    row |= {"why": answer.get("why") if isinstance(answer, dict) else None, "output_tokens": tokens}
    row["minutes"] = round((time.time() - start) / 60, 1)
    with open(out / "sessions.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def summary(out: Path) -> str:
    rows = [json.loads(x) for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    lines = [
        "| Arm | Sessions | Reasons concluded | Wrong | Left unknown | False alarm avoided (w4) | Runs | Tokens |"
    ]
    lines.append("|" + "---|" * 8)
    for arm in dict.fromkeys(r["arm"] for r in rows):
        mine = [r for r in rows if r["arm"] == arm]
        why, luck = [r for r in mine if r["task"] != "w4"], [r for r in mine if r["task"] == "w4"]
        s = lambda k, rs=why: sum(r[k] for r in rs)  # noqa: E731
        lines.append(
            f"| {arm} | {len(mine)} | {s('backed')} of {3 * len(why)} | {s('wrong', mine)} | {s('unknown')} "
            f"| {s('right', luck)} of {len(luck)} | {s('runs', mine)} | {s('output_tokens', mine):,} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--tasks", default=",".join(TASKS))
    p.add_argument("--rounds", default="0")
    p.add_argument("--arms", default="plain,plugin")
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--minutes", type=int, default=40)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "plugin").exists():  # only what the plugin needs: this folder holds the answers
        for part in (".claude-plugin", "hooks", "skills", "src"):
            shutil.copytree(ROOT / part, out / "plugin" / part, ignore=shutil.ignore_patterns("__pycache__"))
    jobs = [
        (out, t, int(r), arm, a)
        for r in a.rounds.split(",")
        for t in a.tasks.split(",")
        for arm in a.arms.split(",")
    ]
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(lambda job: session(*job), jobs))
    print(summary(out))


if __name__ == "__main__":
    main()
