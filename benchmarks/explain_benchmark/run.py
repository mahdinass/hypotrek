"""Make every run, then judge it. usage: run.py OUT_DIR HOUSES_CSV [NAME ...]"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

from scenarios import GOALS, SCENARIOS, script

from hypotrek.explain import write_note


def main() -> None:
    out, houses = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    names = sys.argv[3:] or list(SCENARIOS)
    for name in names:
        task, _, planted, _ = SCENARIOS[name]
        folder = out / name
        folder.mkdir(parents=True)
        (folder / "train_recorded.py").write_text(script(name, record=True))
        (folder / "train.py").write_text(script(name))
        done = subprocess.run(
            [sys.executable, "train_recorded.py", str(houses)], cwd=folder, capture_output=True, text=True
        )
        if done.returncode:
            print(name, "crashed", done.stderr[-500:])
            continue
        verdict, _ = write_note(folder / "recorded")
        with open(folder / "log.csv") as f:
            score = [float(r["val_score"]) for r in csv.DictReader(f) if r["val_score"]][-1]
        named = [c["id"] for c in verdict["causes"]]
        harmful = not score >= GOALS[task][0]
        row = {
            "run": name,
            "task": task,
            "planted": planted,
            "score": round(score, 3),
            "missed_goal": harmful,
            "verdict": verdict["verdict"],
            "named": named,
            "possible": [c["id"] for c in verdict["still_possible"]],
        }
        with open(out / "results.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
