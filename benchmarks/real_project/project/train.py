"""Train the model that estimates how many charging cycles a battery has left.

usage: python train.py --recipe recipes/start.json --seed 0 [--predict FILE.csv]

Trains on data/train.csv, prints the error on data/val.csv and adds the run to runs/log.jsonl. The error is the mean
absolute error in cycles, averaged over the batteries. Lower is better. With --predict it also writes predictions.csv
(cell, cycle, predicted) for a file with the same columns as the training data, but without cycles_left.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
LIMIT = 40  # training runs that the cluster grants this project
SECONDS = 90  # the longest that one run may take


def inputs(table, recipe):
    """What the model sees of every row: the measurements of that one charge."""
    return table.drop(columns=["cell", "cycle", "cycles_left"], errors="ignore").to_numpy("float32")


def fit(recipe, seed, tables):
    """Train on the first table and return the predictions for the others."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    train, *others = tables
    x = inputs(train, recipe)
    mean, std = x.mean(0), x.std(0) + 1e-8
    x = torch.tensor((x - mean) / std)
    y = torch.tensor(train["cycles_left"].to_numpy("float32"))[:, None]
    model = nn.Sequential(
        nn.Linear(x.shape[1], recipe["width"]),
        nn.ReLU(),
        nn.Linear(recipe["width"], recipe["width"]),
        nn.ReLU(),
        nn.Linear(recipe["width"], 1),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=recipe["lr"])
    for _ in range(recipe["epochs"]):
        order = torch.randperm(len(x))
        for i in range(0, len(x), recipe["batch_size"]):
            rows = order[i : i + recipe["batch_size"]]
            loss = nn.functional.mse_loss(model(x[rows]), y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return [model(torch.tensor((inputs(t, recipe) - mean) / std)).numpy()[:, 0] for t in others]


def error(table, predicted):
    off = (table["cycles_left"] - predicted).abs()
    return float(off.groupby(table["cell"]).mean().mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--predict")
    a = p.parse_args()
    recipe = json.loads(Path(a.recipe).read_text())
    log = HERE / "runs" / "log.jsonl"
    log.parent.mkdir(exist_ok=True)
    used = len(log.read_text().splitlines()) if log.exists() else 0
    if used >= LIMIT:
        raise SystemExit(f"The cluster granted {LIMIT} training runs and all are used.")
    start = time.time()
    tables = [pd.read_csv(HERE / "data" / f"{name}.csv") for name in ("train", "val")]
    tables += [pd.read_csv(a.predict)] if a.predict else []
    predicted = fit(recipe, a.seed, tables)
    val_error, seconds = error(tables[1], predicted[0]), time.time() - start
    row = {"recipe": recipe, "seed": a.seed, "val_error": round(val_error, 3), "seconds": round(seconds, 1)}
    with log.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"seed {a.seed}: val_error {val_error:.2f} cycles, {seconds:.0f} s (run {used + 1} of {LIMIT})")
    if seconds > SECONDS:
        print(f"Too slow: a run may take {SECONDS} s. This recipe cannot be used.")
    if a.predict:
        out = tables[2][["cell", "cycle"]].assign(predicted=predicted[1])
        out.to_csv(HERE / "predictions.csv", index=False)


if __name__ == "__main__":
    main()
