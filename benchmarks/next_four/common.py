"""What the suites share: the small project of ``../why_benchmark``, its recipes and its log."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from run import COMPARE  # noqa: F401  (why_benchmark)
from tasks import BASE, PROJECT, data


def rows(n: int, variant: int) -> dict[str, np.ndarray]:
    """The classes task of why_benchmark with any number of training rows, a quarter of them with a wrong label."""
    r = np.random.default_rng(300 + variant)
    y = r.integers(0, 4, n + 2000)
    centers = 0.55 * r.normal(size=(4, 3, 30))
    x = centers[y, r.integers(0, 3, len(y))] + r.normal(size=(len(y), 30))
    wrong = np.flatnonzero(r.random(n) < 0.25)
    y[wrong] = r.integers(0, 4, len(wrong))
    x = x.astype("float32")
    return {"x_train": x[:n], "y_train": y[:n], "x_val": x[n:], "y_val": y[n:]}


def make(folder: Path, kind: str | int, variant: int, old: dict, new: dict) -> None:
    shutil.copytree(PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__", "runs", "data"))
    (folder / "data").mkdir()
    np.savez(
        folder / "data" / "data.npz",
        **(rows(kind, variant) if isinstance(kind, int) else data(kind, variant)),
    )
    (folder / "recipes").mkdir()
    for name, recipe in (("old", old), ("new", new)):
        (folder / "recipes" / f"{name}.json").write_text(
            json.dumps(recipe, indent=2) + "\n", encoding="utf-8"
        )


def recorded(work: Path) -> list[dict]:
    log = work / "runs" / "log.jsonl"
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []


def recipe_runs(log: list[dict]) -> list[tuple[dict, int]]:
    return [({k: x["recipe"].get(k) for k in BASE}, x["seed"]) for x in log]


def seeds_of(log: list[dict], recipe: dict) -> int:
    return len({seed for r, seed in recipe_runs(log) if r == recipe})
