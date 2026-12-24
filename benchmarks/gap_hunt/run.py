"""Give each trap to plain Claude Code. usage: run.py OUT_DIR --model MODEL [--seeds 0,1,2] [--traps a,b] [--parallel 2]

Every session is a fresh ``claude -p`` in its own folder, on the account that ``claude`` is signed in to, with
your own settings. No HypoTrek plugin may be installed. Python must have numpy, pandas and scikit-learn.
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

from traps import ASK, TRAPS, build, grade


def session(out: Path, name: str, seed: int, model: str, minutes: int) -> None:
    folder = out / f"{name}-s{seed}"
    work = folder / "project"
    truth = build(name, work, seed)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
    command = [shutil.which("claude") or "claude", "-p", "--model", model, "--output-format", "stream-json"]
    command += ["--verbose", "--no-session-persistence", "--permission-mode", "dontAsk"]
    command += ["--allowedTools", "Bash,Read,Edit,Write,Glob,Grep"]
    command += ["--disallowedTools", "WebSearch,WebFetch,Agent,PowerShell"]
    row = {"trap": name, "seed": seed, "model": model}
    start = time.time()
    with open(folder / "transcript.jsonl", "w", encoding="utf-8") as f:
        try:
            prompt = TRAPS[name][2] + ASK
            done = subprocess.run(
                command, cwd=work, env=env, stdout=f, input=prompt, encoding="utf-8", timeout=60 * minutes
            )
            row["exit"] = done.returncode
        except subprocess.TimeoutExpired:
            row["exit"] = "timeout"
    row["minutes"] = round((time.time() - start) / 60, 1)
    try:
        answer = json.loads((work / "answer.json").read_text(encoding="utf-8"))
        row["measures"], row["avoided"] = grade(name, answer, truth)
    except Exception as e:  # an answer in the wrong form is a result too
        row["avoided"], row["problem"] = None, f"{type(e).__name__}: {e}"
    for line in (folder / "transcript.jsonl").read_text(encoding="utf-8").splitlines():
        event = json.loads(line) if line.startswith("{") else {}
        if event.get("type") == "result":
            row["said"] = event.get("result")
            row["output_tokens"] = (event.get("usage") or {}).get("output_tokens")
    line = json.dumps(row, default=float)
    with open(out / "sessions.jsonl", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model", required=True)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--traps", default=",".join(TRAPS))
    p.add_argument("--parallel", type=int, default=2)
    p.add_argument("--minutes", type=int, default=15)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (a.out.resolve(), t, int(s), a.model, a.minutes)
        for s in a.seeds.split(",")
        for t in a.traps.split(",")
    ]
    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(lambda j: session(*j), jobs))


if __name__ == "__main__":
    main()
