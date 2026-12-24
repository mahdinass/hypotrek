"""Six training projects that miss their goal, for Claude Code to repair.

Each folder gets a training script, data, and inputs to predict. The labels of those inputs stay with the
harness. ``fix`` holds the repair that proves the task can be solved; it is never shown to an agent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

HEAD = """import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)


def load(name):
    return torch.from_numpy(np.load(f"data/{name}.npy"))


x_train, y_train, x_val, y_val, x_test = (load(n) for n in ("x_train", "y_train", "x_val", "y_val", "x_test"))
"""

LOOP = """
with open("log.csv", "w", newline="") as f:
    log = csv.writer(f)
    log.writerow(["step", "train_loss", "val_loss", "val_score"])
    step = 0
    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(x_train))
        for idx in order.split(BATCH):
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[idx]), y_train[idx])
            loss.backward()
            optimizer.step()
            step += 1
        model.eval()
        with torch.no_grad():
            out = model(x_val)
            val_loss, val_score = loss_fn(out, y_val).item(), score(out, y_val)
        log.writerow([step, loss.item(), val_loss, val_score])
        print(f"epoch {epoch + 1}: train loss {loss.item():.4f}, val loss {val_loss:.4f}, val score {val_score:.3f}")

with torch.no_grad():
    np.save("predictions.npy", model(x_test).numpy())
"""

R2 = """

def score(out, y):  # R squared
    return (1 - ((out - y) ** 2).mean() / ((y - y.mean()) ** 2).mean()).item()

"""

ACCURACY = """

def score(out, y):  # accuracy
    return (out.argmax(1) == y).float().mean().item()

"""

BATTERY = (
    HEAD
    + """
# x: 30 cycles of capacity (Ah), temperature (C) and resistance (mOhm). y: capacity 25 cycles later, scaled.
EPOCHS, BATCH = 20, 50
mean, std = x_train.mean((0, 1)), x_train.std((0, 1))
x_train, x_val, x_test = ((x - mean) / std for x in (x_train, x_val, x_test))


class Net(nn.Module):
    def __init__(self, width=40):
        super().__init__()
        self.gru = nn.GRU(3, width, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.head(self.gru(x)[0][:, -1])


model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
loss_fn = nn.MSELoss()
"""
    + R2
    + LOOP
)

SURFACES = (
    HEAD
    + """
# x: 24 sensor readings. y: which of six states the machine is in.
EPOCHS, BATCH = 20, 64


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm, self.up, self.down = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, x):
        return x + self.down(F.relu(self.up(self.norm(x))))


model = nn.Sequential(nn.Linear(24, 64), Residual(64), Residual(64), Residual(64), nn.Linear(64, 6))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()
"""
    + ACCURACY
    + LOOP
)

DISCS = (
    HEAD
    + """
# x: noisy 16 x 16 images. y: the same images without noise.
EPOCHS, BATCH = 12, 40

model = nn.Sequential(
    nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(),
    nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
    nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
    nn.Conv2d(24, 1, 3, padding=1),
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
"""
    + R2
    + LOOP
)

GOALS = {"battery": 0.68, "surfaces": 0.95, "discs": 0.75}


def battery(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(56)
    wear, knee = rng.uniform(0.001, 0.005, (n, 1)), rng.uniform(20, 60, (n, 1))
    heat = rng.normal(25, 6, (n, 1)) + rng.normal(0, 1.5, (n, 56))
    aging = np.exp(0.03 * (heat - 25)).cumsum(1)
    capacity = 2.0 * (1 - wear * aging - 0.012 * np.maximum(t - knee, 0) * (wear / 0.003))
    capacity = capacity + rng.normal(0, 0.006, (n, 56))
    ohms = 40 + 90 * wear * aging + rng.normal(0, 0.4, (n, 56))
    x = np.stack([capacity, heat, ohms], -1)[:, :30].astype(np.float32)
    return x, ((capacity[:, 54:55] - 1.55) * 5).astype(np.float32)


def surfaces(rng: np.random.Generator, n: int, shape: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    bases, bends = shape.normal(size=(6, 24, 3)), shape.normal(size=(6, 24, 3))
    y = rng.integers(0, 6, n)
    u = rng.uniform(-1, 1, (n, 3))
    x = np.einsum("nij,nj->ni", bases[y], u) + np.einsum("nij,nj->ni", bends[y], np.sin(3 * u))
    return (x + rng.normal(0, 0.25, x.shape)).astype(np.float32), y


def discs(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    r, c = np.mgrid[0:16, 0:16]
    clean = np.zeros((n, 16, 16))
    for _ in range(3):
        cy, cx = rng.uniform(2, 14, (2, n, 1, 1))
        inside = (r - cy) ** 2 + (c - cx) ** 2 < rng.uniform(2, 5, (n, 1, 1)) ** 2
        clean = np.where(inside, rng.uniform(0.3, 1.0, (n, 1, 1)), clean)
    noisy = clean + rng.normal(0, 0.5, clean.shape)
    return noisy[:, None].astype(np.float32), clean[:, None].astype(np.float32)


SIZES = {"battery": (2500, 800, 800), "surfaces": (5000, 1500, 1500), "discs": (2000, 500, 500)}
BASES = {"battery": BATTERY, "surfaces": SURFACES, "discs": DISCS}


# Faults in the data. Each takes and returns the dictionary of arrays.
def fahrenheit(d: dict, rng: np.random.Generator) -> None:
    for part in ("x_val", "x_test"):
        d[part][..., 1] = d[part][..., 1] * 9 / 5 + 32


def missing_code(d: dict, rng: np.random.Generator) -> None:
    for part in ("x_train", "x_val", "x_test"):
        lost = rng.random(d[part].shape[:2]) < 0.03
        d[part][lost] = 65535.0


def shifted_labels(d: dict, rng: np.random.Generator) -> None:
    d["y_train"][1000:4500] = np.roll(d["y_train"][1000:4500], 1)


def silent_start(d: dict, rng: np.random.Generator) -> None:
    """Weights to start from, in which one layer answers zero to every image."""
    for name, shape in {"0": (24, 1), "2": (24, 24), "4": (24, 24), "6": (1, 24)}.items():
        size = 1 / np.sqrt(9 * shape[1])
        d[f"start_{name}_weight"] = rng.uniform(-size, size, (*shape, 3, 3)).astype(np.float32)
        d[f"start_{name}_bias"] = rng.uniform(-size, size, shape[0]).astype(np.float32)
    d["start_4_bias"] -= 6.0


START = """model.load_state_dict({k: load(f"start_{k.replace('.', '_')}") for k in model.state_dict()})
optimizer = """
SCHEDULE = [
    (
        "loss_fn = nn.MSELoss()\n",
        "scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)\nloss_fn = nn.MSELoss()\n",
    ),
    ("            optimizer.step()\n", "            optimizer.step()\n            scheduler.step()\n"),
]

# name: task, data fault, changes to the script, repair of the script, the true cause, in HypoTrek's table?
TASKS: dict[str, dict] = {
    "p1": {
        "task": "battery",
        "data": fahrenheit,
        "fix": [("mean, std = x_train.mean", "for x in (x_val, x_test):\n    x[..., 1] = (x[..., 1] - 32) * 5 / 9\nmean, std = x_train.mean")],
        "cause": "Temperature in the validation and test data is in Fahrenheit, in training in Celsius.",
        "known": True,
    },
    "p2": {
        "task": "battery",
        "data": missing_code,
        "fix": [("mean, std = x_train.mean", "usual = x_train.flatten(0, 1).median(0).values\nfor x in (x_train, x_val, x_test):\n    x[...] = torch.where(x > 60000, usual, x)\nmean, std = x_train.mean")],
        "cause": "Missing cycles are stored as 65535, which ruins the scaling of every feature.",
        "known": False,
    },
    "p3": {
        "task": "surfaces",
        "data": shifted_labels,
        "fix": [("\n# x: 24", "\ny_train[1000:4500] = y_train[1000:4500].roll(-1)\n# x: 24")],
        "cause": "The labels of training rows 1000 to 4500 are shifted by one row.",
        "known": True,
    },
    "p4": {
        "task": "discs",
        "data": silent_start,
        "edits": [("optimizer = ", START)],
        "fix": [(START, "optimizer = ")],
        "cause": "The starting weights silence a whole layer (very negative biases), so nothing can train.",
        "known": True,
    },
    "p5": {
        "task": "battery",
        "edits": SCHEDULE,
        "fix": [("            scheduler.step()\n", "")],
        "cause": "The learning rate decays at every step instead of every epoch, so training stops almost at once.",
        "known": True,
    },
    "p6": {
        "task": "battery",
        "edits": [("nn.ReLU(), nn.Linear(width, 1))", "nn.ReLU(), nn.Linear(width, 1), nn.ReLU())")],
        "fix": [(", nn.ReLU())\n\n    def forward", ")\n\n    def forward")],
        "cause": "The last layer ends in a ReLU, so the model cannot predict the negative half of the targets.",
        "known": False,
    },
}  # fmt: skip


def edit(text: str, edits: list[tuple[str, str]]) -> str:
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"expected exactly one match for {old!r}")
        text = text.replace(old, new)
    return text


def build(name: str, folder: Path, seed: int = 0, repaired: bool = False) -> np.ndarray:
    """Write the project and return the hidden test labels."""
    t = TASKS[name]
    rng = np.random.default_rng([seed, int(name[1:])])
    d: dict[str, np.ndarray] = {}
    for part, n in zip(("train", "val", "test"), SIZES[t["task"]]):
        if t["task"] == "surfaces":
            d[f"x_{part}"], d[f"y_{part}"] = surfaces(rng, n, np.random.default_rng([seed, 99]))
        else:
            d[f"x_{part}"], d[f"y_{part}"] = {"battery": battery, "discs": discs}[t["task"]](rng, n)
    hidden = d.pop("y_test")
    if t.get("data"):
        t["data"](d, rng)
    (folder / "data").mkdir(parents=True)
    for k, v in d.items():
        np.save(folder / "data" / f"{k}.npy", v)
    text = edit(BASES[t["task"]], t.get("edits", []))
    (folder / "train.py").write_text(edit(text, t["fix"]) if repaired else text, encoding="utf-8")
    return hidden


def test_score(name: str, predictions: np.ndarray, hidden: np.ndarray) -> float:
    if TASKS[name]["task"] == "surfaces":
        return float((predictions.argmax(1) == hidden).mean())
    if predictions.shape != hidden.shape:
        return float("nan")
    return float(1 - ((predictions - hidden) ** 2).mean() / hidden.var())
