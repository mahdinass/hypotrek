"""The same question, answered by ``hypotrek.takeapart`` alone, without Claude. Its rows are graded like the sessions' rows.

usage: tool.py OUT_DIR --cases DIR/HUST-r1-plain,DIR/MIT-r1-plain [--runs 40] [--parallel 3]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from explain import HERE, build

COMMAND = "python train.py --recipe {settings} --seed {seed} --predict data/val.csv"


def answer(out: Path, case: Path, runs: int) -> dict:
    folder = out / f"{case.name}--tool"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp) / "project"
        settings = build(case, work)
        env = os.environ | {"PYTHONPATH": str(HERE.parents[1] / "src"), "PYTHONIOENCODING": "utf-8"}
        words = [sys.executable, "-m", "hypotrek.takeapart", "recipes/start.json", "recipes/final.json"]
        words += ["--run", COMMAND, "--score", "val_error", "--better", "lower", "--runs", str(runs)]
        began = time.time()
        done = subprocess.run(
            [*words, "--keep", "predictions.csv"], cwd=work, env=env, capture_output=True, text=True
        )
        minutes = round((time.time() - began) / 60, 1)
        shutil.copytree(work, folder, ignore=shutil.ignore_patterns("data", "__pycache__"))
        row = {"case": case.name, "arm": "tool", "settings": settings, "minutes": minutes, "output_tokens": 0}
        row["runs"] = len((work / "runs" / "log.jsonl").read_text(encoding="utf-8").splitlines())
        if done.returncode:
            return row | {"problem": done.stderr[-500:]}
        said = json.loads((work / "takeapart" / "answer.json").read_text(encoding="utf-8"))
        said["settings"] = {k: v["says"] for k, v in said["settings"].items()}
        return row | {"answer": {k: said[k] for k in ("settings", "main", "drop")}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--cases", required=True)
    p.add_argument("--runs", type=int, default=40)
    p.add_argument("--parallel", type=int, default=3)
    a = p.parse_args()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = [Path(c).resolve() for c in a.cases.split(",")]
    todo = [c for c in cases if not (out / f"{c.name}--tool").exists()]
    with ThreadPoolExecutor(a.parallel) as pool:
        for row in pool.map(lambda c: answer(out, c, a.runs), todo):
            with open(out / "sessions.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
