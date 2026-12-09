"""Run the four cells of one block (one model) on one task instance, one cell at a time.

    python run_block.py --block claude --task building_energy --seed 999 --prefix pilot

Cells A and C use the v0.2.0 single-agent harness (``../agent_benchmark/run_session.py``); cells
B and D use ``run_team.py``. The order of the cells is shuffled with a seed derived from the block,
task and seed, so that time-of-day effects do not line up with an arm.

The script can be stopped and restarted: a cell with a ``session.json`` is finished and skipped;
a cell directory without one (an interrupted cell) is moved to ``incomplete/`` and run again
once. A cell that hit a subscription usage limit is moved to ``quarantine_ratelimit/`` and the
block stops: that is not an attempt by the agents, and it must be rerun later, not scored.
Each finished cell is scored right away with ``../agent_benchmark/score.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "agent_benchmark"
sys.path.insert(0, str(BENCH))

from common import bench_root, session_dir  # noqa: E402
from run_session import hypotrek_python  # noqa: E402

ARMS = {
    "single-baseline": ("A", "single"),
    "single-hypotrek": ("C", "single"),
    "team-baseline": ("B", "team"),
    "team-hypotrek": ("D", "team"),
}
RATE_LIMIT = re.compile(r"hit your [\w -]*limit|usage limit|rate limit reached", re.IGNORECASE)


def cell_id(prefix: str, task: str, seed: int, block: str, arm: str) -> str:
    return f"{prefix}-{task}-s{seed}-{block}-{arm}"


def order(block: str, task: str, seed: int) -> list[str]:
    arms = list(ARMS)
    random.Random(f"{block}:{task}:{seed}").shuffle(arms)
    return arms


def _command(block: str, arm: str, task: str, seed: int, sid: str) -> tuple[list[str], Path]:
    py = str(hypotrek_python())
    if ARMS[arm][1] == "single":
        cond = "baseline" if arm == "single-baseline" else "hypotrek"
        return [
            py, "run_session.py", "--agent", block, "--condition", cond,
            "--task", task, "--seed", str(seed), "--session-id", sid,
        ], BENCH  # fmt: skip
    return [
        py, "run_team.py", "--block", block, "--arm", arm,
        "--task", task, "--seed", str(seed), "--session-id", sid,
    ], HERE  # fmt: skip


def _limit_message(sdir: Path) -> str | None:
    """The CLI's usage-limit error, if any session of the cell ended on one.

    Only error lines count (a Codex ``error`` / ``turn.failed`` event, a Claude ``result`` event),
    so an agent writing the words "rate limit" in its notes does not trigger it.
    """
    for f in sdir.rglob("transcript.jsonl"):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if RATE_LIMIT.search(line) and re.search(r'"type":\s*"(error|turn\.failed|result)"', line):
                return line[:500]
    return None


def reset_time(message: str, now: datetime) -> datetime | None:
    """When a usage limit resets, from the CLI's message, in local time; None if not stated.

    Codex: "... try again at 4:40 AM."  Claude: "... resets 5pm" or "...|<unix seconds>".
    """
    m = re.search(r"\|(\d{10})\b", message)
    if m:
        return datetime.fromtimestamp(int(m.group(1)))
    m = re.search(r"(?:try again at|resets(?: at)?)\s+(\d{1,2})(?::(\d{2}))?\s*([ap])\.?m\b", message, re.I)
    if not m:
        return None
    hour = int(m.group(1)) % 12 + (12 if m.group(3).lower() == "p" else 0)
    t = now.replace(hour=hour, minute=int(m.group(2) or 0), second=0, microsecond=0)
    return t if t > now else t + timedelta(days=1)


def run_block(
    block: str,
    task: str,
    seed: int,
    prefix: str,
    log: Path,
    max_limit_waits: int = 12,
    arms: list[str] | None = None,
) -> None:
    def say(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{block}] {msg}"
        print(line, flush=True)
        with open(log, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    waits = 0
    for arm in order(block, task, seed):
        if arms and arm not in arms:
            continue
        sid = cell_id(prefix, task, seed, block, arm)
        while True:
            outcome = _run_cell(block, arm, task, seed, sid, say)
            if outcome != "limited":
                break
            # Wait out the subscription's limit; never switch model or account.
            waits += 1
            if waits > max_limit_waits:
                say(f"stopping: {max_limit_waits} usage-limit waits in this block")
                return
            msg = _last_limit.get(sid, "")
            until = reset_time(msg, datetime.now()) or datetime.now() + timedelta(minutes=30)
            until += timedelta(minutes=3)
            say(f"waiting until {until:%Y-%m-%d %H:%M} for the usage limit to reset, then rerunning {sid}")
            while datetime.now() < until:
                time.sleep(30)


_last_limit: dict[str, str] = {}


def _run_cell(block: str, arm: str, task: str, seed: int, sid: str, say: Any) -> str:
    """Run one cell to completion: 'done', 'skipped', 'failed' or 'limited'."""
    if True:
        sdir = session_dir(sid)
        if (sdir / "session.json").exists():
            say(f"skip {sid}: finished")
            return "skipped"
        for attempt in (1, 2):
            if sdir.exists():
                dest = bench_root() / "incomplete" / f"{sid}-{int(time.time())}"
                dest.parent.mkdir(exist_ok=True)
                shutil.move(str(sdir), str(dest))
                say(f"moved an interrupted {sid} to {dest.name}")
            cmd, cwd = _command(block, arm, task, seed, sid)
            say(f"start {sid} (attempt {attempt})")
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=cwd, check=False, capture_output=True, text=True)
            limit = _limit_message(sdir) if sdir.exists() else None
            if limit:
                # Not an attempt by the agents: set aside (kept and reported), rerun after the reset.
                dest = bench_root() / "quarantine_ratelimit" / f"{sid}-{int(time.time())}"
                dest.parent.mkdir(exist_ok=True)
                shutil.move(str(sdir), str(dest))
                _last_limit[sid] = limit
                say(f"usage limit in {sid}: set aside as {dest.name}")
                return "limited"
            if (sdir / "session.json").exists():
                break
            say(f"{sid} failed (exit {proc.returncode}): {proc.stderr.strip()[-600:]}")
        else:
            say(f"{sid} failed twice; continuing with the next cell")
            return "failed"
        score = subprocess.run(
            [str(hypotrek_python()), "score.py", sid], cwd=BENCH, check=False, capture_output=True, text=True
        )
        say(
            f"done {sid} in {time.time() - t0:.0f}s; score: {score.stdout.strip()[-300:]} {score.stderr.strip()[-300:]}"
        )
        return "done"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", choices=["claude", "codex"], required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--prefix", required=True, help="'pilot' for pilot cells; 'main' for the confirmatory run"
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--arms", nargs="*", choices=list(ARMS), help="Only these arms (engineering pilots)")
    args = ap.parse_args()
    arms = [a for a in order(args.block, args.task, args.seed) if not args.arms or a in args.arms]
    print(json.dumps([cell_id(args.prefix, args.task, args.seed, args.block, a) for a in arms], indent=1))
    if args.dry_run:
        return
    run_block(
        args.block,
        args.task,
        args.seed,
        args.prefix,
        bench_root() / f"{args.prefix}-blocks.log",
        arms=args.arms,
    )


if __name__ == "__main__":
    main()
