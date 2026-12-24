"""Measure the true answers. usage: truth.py SUITE [SEEDS] [ROUNDS]   (python with PyTorch)"""

from __future__ import annotations

import importlib
import statistics as st
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "why_benchmark"), str(HERE.parent / "why_benchmark" / "project")]


def one(job: tuple) -> float:
    import train

    folder, recipe, seed = job
    train.HERE = Path(folder)
    return train.fit(recipe, seed)[-1]["val_score"]


def main() -> None:
    suite = importlib.import_module(f"suite_{sys.argv[1]}")
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    rounds = [int(r) for r in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]
    good = True
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as pool:
        for name in suite.TASKS:
            for v in rounds:
                folder = Path(tmp) / f"{name}-{v}"
                suite.build(name, v, folder)
                recipes = suite.recipes(name)
                jobs = [(str(folder), r, s) for r in recipes.values() for s in range(3000, 3000 + n)]
                y = list(pool.map(one, jobs, chunksize=2))
                got = {k: y[i * n : (i + 1) * n] for i, k in enumerate(recipes)}
                text, ok = suite.true(name, got)
                good &= ok
                print(f"{name} round {v}: {text} {'ok' if ok else 'NOT AS STATED'}", flush=True)
    raise SystemExit(0 if good else 1)


def gain(got: dict, key: str) -> tuple[float, float]:
    """Mean gain over the old recipe, and how much one pair of seeds varies."""
    d = [b - a for a, b in zip(got["old"], got[key], strict=True)]
    return st.fmean(d), st.stdev(d)


if __name__ == "__main__":
    main()
