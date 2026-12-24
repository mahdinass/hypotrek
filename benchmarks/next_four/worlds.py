"""Train the made-up projects of idea 5. usage: worlds.py OUT.jsonl FIRST LAST   (python with PyTorch, about 40 minutes)

Then worlds.py pack TRIAL.jsonl COUNT.jsonl writes advice_worlds.json, which the suite reads. Used: 0 to 80 and 100 to 180.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WHY = HERE.parent / "why_benchmark"
sys.path[:0] = [str(WHY), str(WHY / "project")]
from tasks import BASE  # noqa: E402

CHANGES = {
    "input_noise": lambda b: {"input_noise": 1.0},
    "dropout": lambda b: {"dropout": 0.4},
    "weight_decay": lambda b: {"weight_decay": 0.3},
    "layer_norm": lambda b: {"layer_norm": True},
    "residual": lambda b: {"residual": True},
    "cosine": lambda b: {"schedule": "cosine"},
    "lr_up": lambda b: {"lr": b["lr"] * 4},
    "lr_down": lambda b: {"lr": b["lr"] * 0.25},
    "longer": lambda b: {"updates": b["updates"] * 3},
    "wider": lambda b: {"width": b["width"] * 2},
}
SEEDS = 4


def data(kind: str, rows: int, noise: float, v: int) -> dict[str, np.ndarray]:
    r = np.random.default_rng(900 + v)
    if kind == "curve":
        x = r.normal(size=(rows + 1500, 12))
        w = r.normal(size=(12, 3))
        y = np.sin(0.6 * x @ w[:, 0]) + 0.3 * np.tanh(0.5 * x @ w[:, 1]) * (x @ w[:, 2])
        y = (y - y.mean()) / y.std()
        y[:rows] += 2 * noise * r.normal(size=rows)
    else:
        if kind == "digits":
            from sklearn.datasets import load_digits

            digits = load_digits()
            order = r.permutation(len(digits.target))
            x, y = (digits.data[order] / 16 - 0.3) / 0.37, digits.target[order]
            rows = min(rows, 1100)
        else:
            y = r.integers(0, 4, rows + 1500)
            centers = 0.55 * r.normal(size=(4, 3, 30))
            x = centers[y, r.integers(0, 3, len(y))] + r.normal(size=(len(y), 30))
        wrong = np.flatnonzero(r.random(rows) < noise)
        y = y.copy()
        y[wrong] = r.integers(0, y.max() + 1, len(wrong))
    x = x.astype("float32")
    return {"x_train": x[:rows], "y_train": y[:rows], "x_val": x[rows:], "y_val": y[rows:]}


def setup(v: int) -> tuple[dict, dict]:
    """The data and the base version of project number v."""
    r = np.random.default_rng(5000 + v)

    def spread(a: float, b: float) -> float:
        return float(np.exp(r.uniform(np.log(a), np.log(b))))

    kind = ["classes", "curve", "digits"][v % 3]
    d = {"kind": kind, "rows": int(spread(200, 4000)), "noise": round(r.uniform(0, 0.35), 2)}
    base = {
        "depth": int(r.integers(2, 11)),
        "width": int(r.choice([32, 64, 128, 256])),
        "lr": round(spread(1e-4, 1e-2), 6),
        "updates": int(spread(200, 1500)) // 10 * 10,
    }
    return d, BASE | base


def one(job: tuple) -> list[dict]:
    import train

    folder, recipe, seed = job
    train.HERE = Path(folder)
    return train.fit(recipe, seed)


def make(out: Path, first: int, last: int) -> None:
    done = {json.loads(x)["v"] for x in out.read_text().splitlines()} if out.exists() else set()
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as pool, open(out, "a") as f:
        waiting = []
        for v in (v for v in range(first, last) if v not in done):
            d, base = setup(v)
            folder = Path(tmp) / str(v)
            (folder / "data").mkdir(parents=True)
            np.savez(folder / "data" / "data.npz", **data(**d, v=v))
            versions = {"base": base} | {k: base | change(base) for k, change in CHANGES.items()}
            jobs = {
                k: [pool.submit(one, (str(folder), recipe, s)) for s in range(SEEDS)]
                for k, recipe in versions.items()
            }
            waiting.append((v, d, base, jobs))
        for v, d, base, jobs in waiting:
            runs = {k: [j.result() for j in js] for k, js in jobs.items()}
            runs = {k: c if k == "base" else [x[-1]["val_score"] for x in c] for k, c in runs.items()}
            f.write(json.dumps({"v": v, "data": d, "base": base, "runs": runs}) + "\n")
            f.flush()


def pack(path: str) -> list[dict]:
    """What the suite needs. A score below 0, or none at all, is no better than guessing and counts as 0."""

    def score(x: float) -> float:
        return round(max(0.0, x), 4) if math.isfinite(x) else 0.0

    def loss(x: float) -> float:
        return float(f"{x:.4g}") if math.isfinite(x) and x < 1e6 else 1e6

    out = []
    for w in sorted(map(json.loads, Path(path).read_text().splitlines()), key=lambda w: w["v"]):
        curves = w["runs"].pop("base")
        log = [
            [
                {
                    "step": p["step"],
                    "train_loss": loss(p["train_loss"]),
                    "val_loss": loss(p["val_loss"]),
                    "val_score": score(p["val_score"]),
                }
                for p in c
            ]
            for c in curves
        ]
        scores = {"base": [score(c[-1]["val_score"]) for c in curves]}
        scores |= {k: [score(y) for y in ys] for k, ys in w["runs"].items()}
        setting = {"data": w["data"]["kind"], "train_rows": w["data"]["rows"]} | w["base"]
        out.append({"setup": setting, "base_log": log, "scores": scores})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "pack":
        packed = {"trial": pack(sys.argv[2]), "count": pack(sys.argv[3])}
        (HERE / "advice_worlds.json").write_text(json.dumps(packed, separators=(",", ":")) + "\n")
    else:
        make(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
