"""Run the whole benchmark: every task x seed x agent x condition, a few sessions at a time.

    python orchestrate.py [--parallel 3] [--only claude|codex] [--dry-run]

The order is shuffled with a fixed seed so that time-of-day effects (rate limits, machine load)
are spread across conditions. Finished sessions are skipped, so the script can be restarted.
Each finished session is scored right away.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

from common import AGENTS, CONDITIONS, SEEDS, TASK_IDS, bench_root, session_dir
from run_session import hypotrek_python

HERE = Path(__file__).resolve().parent


def plan(agents: list[str]) -> list[dict]:
    items = [
        {"agent": a, "condition": c, "task": t, "seed": s}
        for t in TASK_IDS
        for s in SEEDS
        for a in agents
        for c in CONDITIONS
    ]
    random.Random(20261208).shuffle(items)
    return items


def sid(item: dict) -> str:
    return f"{item['task']}-s{item['seed']}-{item['agent']}-{item['condition']}"


def worker(queue: list[dict], lock: threading.Lock, log: Path) -> None:
    while True:
        with lock:
            if not queue:
                return
            item = queue.pop(0)
        s = sid(item)
        t0 = time.time()
        with open(log, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} start {s}\n")
        subprocess.run(
            [
                str(hypotrek_python()),
                "run_session.py",
                "--agent",
                item["agent"],
                "--condition",
                item["condition"],
                "--task",
                item["task"],
                "--seed",
                str(item["seed"]),
            ],
            cwd=HERE,
            check=False,
            capture_output=True,
        )
        score = subprocess.run(
            [str(hypotrek_python()), "score.py", s], cwd=HERE, check=False, capture_output=True, text=True
        )
        with open(log, "a", encoding="utf-8") as f:
            f.write(
                f"{time.strftime('%H:%M:%S')} done {s} in {time.time() - t0:.0f}s; "
                f"score: {score.stdout.strip()[-200:]} {score.stderr.strip()[-300:]}\n"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--only", choices=AGENTS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    items = [
        i
        for i in plan([args.only] if args.only else AGENTS)
        if not (session_dir(sid(i)) / "session.json").exists()
    ]
    print(json.dumps([sid(i) for i in items], indent=1))
    if args.dry_run:
        return
    log = bench_root() / "orchestrate.log"
    lock = threading.Lock()
    threads = [threading.Thread(target=worker, args=(items, lock, log)) for _ in range(args.parallel)]
    for t in threads:
        t.start()
        time.sleep(20)  # stagger start-up
    for t in threads:
        t.join()
    print("all sessions finished", file=sys.stderr)


if __name__ == "__main__":
    main()
