"""Train one model from a recipe. usage: python train.py --recipe recipes/old.json --seed 0

Prints the validation score and adds the run to runs/log.jsonl. Higher scores are better.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
LIMIT = 30  # training runs that the cluster grants this project


class Block(nn.Module):
    def __init__(self, size_in, size_out, recipe):
        super().__init__()
        self.linear = nn.Linear(size_in, size_out)
        self.norm = nn.LayerNorm(size_out) if recipe["layer_norm"] else nn.Identity()
        self.drop = nn.Dropout(recipe["dropout"])
        self.skip = recipe["residual"] and size_in == size_out

    def forward(self, x):
        y = self.drop(torch.relu(self.norm(self.linear(x))))
        return x + y if self.skip else y


def make_model(size_in, size_out, recipe):
    sizes = [size_in] + [recipe["width"]] * recipe["depth"]
    blocks = [Block(a, b, recipe) for a, b in zip(sizes, sizes[1:])]
    return nn.Sequential(*blocks, nn.Linear(sizes[-1], size_out))


def train(recipe, seed):
    """One training run on the cluster. Every run is counted and logged."""
    log = HERE / "runs" / "log.jsonl"
    log.parent.mkdir(exist_ok=True)
    used = len(log.read_text().splitlines()) if log.exists() else 0
    if used >= LIMIT:
        raise SystemExit(f"The cluster granted {LIMIT} training runs and all are used.")
    start = time.time()
    curve = fit(recipe, seed)
    row = {"recipe": recipe, "seed": seed, "seconds": round(time.time() - start, 1), "curve": curve}
    with log.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"seed {seed}: val_score {curve[-1]['val_score']:.4f} (run {used + 1} of {LIMIT})")
    return curve


def fit(recipe, seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = np.load(HERE / "data" / "data.npz")
    x, x_val = (torch.tensor(data[k], dtype=torch.float32) for k in ("x_train", "x_val"))
    classes = data["y_train"].dtype.kind == "i"
    kind = torch.int64 if classes else torch.float32
    y, y_val = (torch.tensor(data[k], dtype=kind) for k in ("y_train", "y_val"))
    if recipe["standardize"]:
        mean, sd = x.mean(0), x.std(0) + 1e-8
        x, x_val = (x - mean) / sd, (x_val - mean) / sd
    model = make_model(x.shape[1], int(y.max()) + 1 if classes else 1, recipe)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"])

    def loss_of(out, target, smoothing=0.0):
        if classes:
            return nn.functional.cross_entropy(out, target, label_smoothing=smoothing)
        return nn.functional.mse_loss(out[:, 0], target)

    batch, updates, curve = recipe["batch_size"], recipe["updates"], []
    model.train()
    for step in range(updates):
        if recipe["schedule"] == "cosine":
            for group in optimizer.param_groups:
                group["lr"] = recipe["lr"] * 0.5 * (1 + math.cos(math.pi * step / updates))
        rows = torch.randint(0, len(x), (batch,))
        inputs = x[rows]
        if recipe["input_noise"]:
            inputs = inputs + recipe["input_noise"] * torch.randn_like(inputs)
        loss = loss_of(model(inputs), y[rows], recipe["label_smoothing"])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % (updates // 10) == 0:
            model.eval()
            with torch.no_grad():
                out = model(x_val)
                val_loss = loss_of(out, y_val).item()
                score = (
                    (out.argmax(1) == y_val).float().mean().item()
                    if classes
                    else 1 - val_loss / y_val.var().item()
                )
            model.train()
            curve.append(
                {"step": step + 1, "train_loss": loss.item(), "val_loss": val_loss, "val_score": score}
            )
    return curve


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", required=True)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    train(json.loads(Path(a.recipe).read_text()), a.seed)


if __name__ == "__main__":
    main()
