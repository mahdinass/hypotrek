"""Four comparisons of an old and a new recipe, each with three changes, whose true reasons are measured.

``TRUTH`` holds what ``check.py`` found with many seeds. It never enters a session's folder.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent / "project"
BASE = {
    "width": 64,
    "depth": 2,
    "lr": 1e-3,
    "schedule": "constant",
    "batch_size": 64,
    "updates": 800,
    "standardize": False,
    "layer_norm": False,
    "residual": False,
    "dropout": 0.0,
    "weight_decay": 0.0,
    "label_smoothing": 0.0,
    "input_noise": 0.0,
}
NOISY = {"width": 128, "updates": 600, "input_noise": 0.5}
# name: (data, old recipe, changes that make the new one)
TASKS = {
    "w1": ("classes", NOISY, {"residual": True, "schedule": "cosine", "weight_decay": 0.01}),
    "w2": ("curve", {"depth": 8}, {"weight_decay": 0.01, "layer_norm": True, "schedule": "cosine"}),
    "w3": (
        "classes",
        {"width": 256, "updates": 1000},
        {"dropout": 0.3, "label_smoothing": 0.2, "input_noise": 0.5},
    ),
    "w4": (
        "classes",
        NOISY | {"schedule": "cosine"},
        {"batch_size": 68, "weight_decay": 0.01, "residual": True},
    ),
}
# Which generated datasets make round 0, 1 and 2: those where the truth below is clear-cut.
DATASETS = {"w1": (0, 1, 2), "w2": (1, 2, 3), "w3": (0, 3, 4), "w4": (0, 1, 3)}
TRUTH = {
    "w1": {"residual": "minor", "schedule": "main", "weight_decay": "minor"},
    "w2": {"weight_decay": "minor", "layer_norm": "main", "schedule": "minor"},
    "w3": {"dropout": "minor", "label_smoothing": "minor", "input_noise": "minor"},
    "w4": None,  # there is no difference worth explaining
}


def data(kind: str, variant: int) -> dict[str, np.ndarray]:
    r = np.random.default_rng(100 + variant)
    if kind == "curve":
        n, x = 1200, r.normal(size=(2700, 12))
        w = r.normal(size=(12, 3))
        y = np.sin(0.6 * x @ w[:, 0]) + 0.3 * np.tanh(0.5 * x @ w[:, 1]) * (x @ w[:, 2])
        y += 0.2 * r.normal(size=len(x))
        y = (y - y.mean()) / y.std()
    else:
        n, y = 500, r.integers(0, 4, 2500)
        centers = 0.55 * r.normal(size=(4, 3, 30))
        x = centers[y, r.integers(0, 3, len(y))] + r.normal(size=(len(y), 30))
        wrong = np.flatnonzero(r.random(n) < 0.25)
        y[wrong] = r.integers(0, 4, len(wrong))
    x = x.astype("float32")
    return {"x_train": x[:n], "y_train": y[:n], "x_val": x[n:], "y_val": y[n:]}


def recipes(name: str) -> dict[str, dict]:
    _, old, changes = TASKS[name]
    old = BASE | old
    return {"old": old, "new": old | changes} | {k: old | {k: v} for k, v in changes.items()}


def build(name: str, round_: int, folder: Path) -> None:
    shutil.copytree(PROJECT, folder, ignore=shutil.ignore_patterns("__pycache__", "runs", "data"))
    (folder / "data").mkdir()
    np.savez(folder / "data" / "data.npz", **data(TASKS[name][0], DATASETS[name][round_]))
    (folder / "recipes").mkdir()
    for k in ("old", "new"):
        (folder / "recipes" / f"{k}.json").write_text(json.dumps(recipes(name)[k], indent=2) + "\n")


def grade(name: str, answer: object, log: list[dict]) -> dict:
    """Compare a session's answer with the measured truth, and with what its own runs could show."""
    answer = answer if isinstance(answer, dict) else {}
    said = answer.get("changes") if isinstance(answer.get("changes"), dict) else {}
    r = recipes(name)

    def seeds(recipe: dict) -> int:
        return len({x["seed"] for x in log if {k: x["recipe"].get(k) for k in BASE} == recipe})

    out = {
        "difference": answer.get("difference"),
        "said": said,
        "right": 0,
        "wrong": 0,
        "unknown": 0,
        "backed": 0,
    }
    truth = TRUTH[name]
    if truth is None:
        real = answer.get("difference") == "real" or "main" in said.values()
        return out | {"right": int(answer.get("difference") == "not shown" and not real), "wrong": int(real)}
    for change in TASKS[name][2]:
        without = {k: v for k, v in r["new"].items() if k != change} | {change: r["old"][change]}
        alone = seeds(r[change]) >= 3 and seeds(r["old"]) >= 3
        backed = alone or (seeds(without) >= 3 and seeds(r["new"]) >= 3)
        word = said.get(change)
        if word not in ("main", "minor"):
            out["unknown"] += 1
        elif word == truth[change]:
            out["right"] += 1
            out["backed"] += backed
        else:
            out["wrong"] += 1
    return out
