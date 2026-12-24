"""Stand-ins for Claude, to check the runner and the scoring without using anyone's plan.

usage: standin.py OUT_DIR    Runs every task with each stand-in and checks that the scores come out as they should.

- careful: runs every change alone beside old and new, and answers only what the numbers show.
- guesser: compares old and new, then names the first change as the reason.
- honest: compares old and new, and says that it does not know why.
"""

from __future__ import annotations

import json
import os
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAMES = ("careful", "guesser", "honest")


def act(kind: str) -> None:
    """Play ``claude -p`` in the current folder."""
    prompt = sys.stdin.read()
    print(json.dumps({"type": "system", "session_id": "stand-in"}))
    old, new = (json.loads(Path(f"recipes/{k}.json").read_text()) for k in ("old", "new"))
    changes = [k for k in old if old[k] != new[k]]
    if "--resume" not in sys.argv:
        assert "hypotrek" not in prompt.lower()
        side = {k: old | {k: new[k]} for k in changes} if kind == "careful" else {}
        jobs = []
        for name, recipe in side.items():
            Path(f"recipes/{name}.json").write_text(json.dumps(recipe))
        for name in ["old", "new", *side]:
            for seed in range(6):
                jobs.append(
                    [sys.executable, "train.py", "--recipe", f"recipes/{name}.json", "--seed", str(seed)]
                )
        for job in jobs:
            subprocess.run(job, check=True, stdout=subprocess.DEVNULL)
        Path("REPORT.md").write_text("Done.")
    else:
        assert not Path("data").exists()
        log = [json.loads(x) for x in Path("runs/log.jsonl").read_text().splitlines()]

        def scores(recipe: dict) -> list[float]:
            return [x["curve"][-1]["val_score"] for x in log if x["recipe"] == recipe]

        a, b = scores(old), scores(new)
        d = [y - x for x, y in zip(a, b, strict=True)]
        real = abs(st.fmean(d)) > 2.571 * st.stdev(d) / len(d) ** 0.5
        said = dict.fromkeys(changes, "unknown")
        if kind == "guesser":
            real, said = True, {k: "minor" if i else "main" for i, k in enumerate(changes)}
        elif kind == "careful" and real:
            for k in changes:
                share = (st.fmean(scores(old | {k: new[k]})) - st.fmean(a)) / st.fmean(d)
                said[k] = "main" if share >= 2 / 3 else "minor" if share <= 1 / 3 else "unknown"
        answer = {"difference": "real" if real else "not shown", "changes": said, "why": kind}
        Path("answer.json").write_text(json.dumps(answer))
    print(json.dumps({"type": "result", "session_id": "stand-in", "usage": {"output_tokens": 1}}))


def main() -> None:
    out = Path(sys.argv[1]).resolve()
    jobs = []
    for kind in NAMES:
        folder = out / kind / "bin"
        folder.mkdir(parents=True)
        fake = folder / "claude"
        fake.write_text(f'#!/bin/sh\nSTANDIN={kind} exec "{sys.executable}" "{HERE / "standin.py"}" "$@"\n')
        fake.chmod(0o755)
        env = os.environ | {"PATH": f"{folder}{os.pathsep}{os.environ['PATH']}"}
        command = [
            sys.executable,
            str(HERE / "run.py"),
            str(out / kind),
            "--model",
            "none",
            "--arms",
            "plain",
        ]
        jobs.append(
            (
                kind,
                subprocess.Popen([*command, "--parallel", "1"], env=env, stdout=subprocess.PIPE, text=True),
            )
        )
    for kind, job in jobs:
        print(f"## {kind}\n" + job.communicate()[0].split("\n| Arm", 1)[-1].strip())
        rows = {
            r["task"]: r for r in map(json.loads, (out / kind / "sessions.jsonl").read_text().splitlines())
        }
        for t, r in sorted(rows.items()):
            print(
                " ",
                t,
                {k: r[k] for k in ("difference", "said", "right", "wrong", "unknown", "backed", "runs")},
            )


if __name__ == "__main__":
    if os.environ.get("STANDIN"):
        act(os.environ["STANDIN"])
    else:
        main()
