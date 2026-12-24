"""Every task must miss its goal as given and reach it once repaired. usage: check.py OUT_DIR [NAME ...]"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tasks import GOALS, TASKS, build, test_score


def one(job: tuple[str, bool]) -> str:
    name, repaired = job
    folder = Path(sys.argv[1]) / f"{name}-{'repaired' if repaired else 'given'}"
    hidden = build(name, folder, repaired=repaired)
    done = subprocess.run([sys.executable, "train.py"], cwd=folder, capture_output=True, text=True)
    if done.returncode:
        return f"{folder.name}: crashed: {done.stderr[-300:]}"
    got, goal = test_score(name, np.load(folder / "predictions.npy"), hidden), GOALS[TASKS[name]["task"]]
    right = (got >= goal) == repaired
    return f"{folder.name:<13} test score {got:7.3f}, goal {goal}: {'as intended' if right else 'NOT as intended'}"


if __name__ == "__main__":
    names = sys.argv[2:] or list(TASKS)
    with ThreadPoolExecutor(2) as pool:
        for line in pool.map(one, [(n, r) for n in names for r in (False, True)]):
            print(line, flush=True)
