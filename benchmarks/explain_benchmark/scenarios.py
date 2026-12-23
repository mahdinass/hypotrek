"""The benchmark's training scripts: three base scripts, and one small change per scenario."""

from __future__ import annotations

HEAD = """import csv
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(SEED)
torch.set_num_threads(1)
"""

LOOP = """
with open("log.csv", "w", newline="") as f:
    log = csv.writer(f)
    log.writerow(["step", "train_loss", "val_loss", "val_score"])
    for step in range(STEPS):
        idx = torch.randint(0, len(x_train), (BATCH,))
        loss = loss_fn(model(x_train[idx]), y_train[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            log.writerow([step, loss.item(), "", ""])
        if step % (STEPS // 20) == STEPS // 20 - 1:
            model.eval()
            with torch.no_grad():
                out = model(x_val)
                val_loss, score = loss_fn(out, y_val).item(), score_fn(out, y_val)
            model.train()
            log.writerow([step, "", val_loss, score])
"""

HOUSES = (
    HEAD
    + """
STEPS, BATCH = 1500, 64
table = np.loadtxt(sys.argv[1], delimiter=",", skiprows=1, dtype=np.float32)
order = np.random.default_rng(SEED).permutation(len(table))[:9000]
x, y = table[order, :-1], table[order, -1:] / 1e5
x_train, x_val, y_train, y_val = x[:7000], x[7000:], y[:7000], y[7000:]
mean, std = x_train.mean(0), x_train.std(0)
x_train = (x_train - mean) / std
x_val = (x_val - mean) / std
x_train, x_val, y_train, y_val = map(torch.from_numpy, (x_train, x_val, y_train, y_val))

model = nn.Sequential(
    nn.Linear(x_train.shape[1], 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 1)
)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()


def score_fn(out, y):
    return (1 - ((out - y) ** 2).mean() / ((y - y.mean()) ** 2).mean()).item()

"""
    + LOOP
)

STRIPES = (
    HEAD
    + """
STEPS, BATCH = 500, 48


def images(n, rng):
    label = rng.integers(0, 4, n)
    angle = label * np.pi / 4 + rng.normal(0, 0.12, n)
    phase, freq = rng.uniform(0, 6.28, n), rng.uniform(0.7, 1.1, n)
    r, c = np.mgrid[0:16, 0:16]
    wave = np.cos(angle)[:, None, None] * r + np.sin(angle)[:, None, None] * c
    img = np.sin(freq[:, None, None] * wave + phase[:, None, None]) + rng.normal(0, 0.9, (n, 16, 16))
    return torch.tensor(img[:, None], dtype=torch.float32), torch.tensor(label)


rng = np.random.default_rng(SEED)
x_train, y_train = images(3000, rng)
x_val, y_val = images(800, rng)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, padding=2)
        self.norm1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 24, 3, padding=1)
        self.norm2 = nn.BatchNorm2d(24)
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(24 * 16, 4)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.norm1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.norm2(self.conv2(x))), 2)
        return self.head(self.drop(x.flatten(1)))


model = Net()
optimizer = torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9)
loss_fn = nn.CrossEntropyLoss()


def score_fn(out, y):
    return (out.argmax(1) == y).float().mean().item()

"""
    + LOOP
)

TOKENS = (
    HEAD
    + """
STEPS, BATCH = 900, 64
rng = np.random.default_rng(SEED)


def sequences(n):
    # Which of the two marker tokens, 1 or 2, comes first?
    x = rng.integers(3, 12, (n, 20))
    for row in x:
        a, b = rng.choice(20, 2, replace=False)
        row[a], row[b] = 1, 2
    y = (x == 1).argmax(1) < (x == 2).argmax(1)
    return torch.tensor(x), torch.tensor(y.astype(np.int64))


x_train, y_train = sequences(4000)
x_val, y_val = sequences(1000)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.up, self.down = nn.Linear(d, 3 * d), nn.Linear(3 * d, d)

    def forward(self, x):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, -1)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class Net(nn.Module):
    def __init__(self, d=32):
        super().__init__()
        self.embed = nn.Embedding(12, d)
        self.position = nn.Parameter(torch.randn(20, d) * 0.1)
        self.blocks = nn.Sequential(Block(d), Block(d))
        self.head = nn.Linear(d, 2)

    def forward(self, x):
        x = self.embed(x) + self.position
        return self.head(self.blocks(x).mean(1))


model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
loss_fn = nn.CrossEntropyLoss()


def score_fn(out, y):
    return (out.argmax(1) == y).float().mean().item()

"""
    + LOOP
)

BASES = {"houses": HOUSES, "stripes": STRIPES, "tokens": TOKENS}
# target score, and the score of a trivial predictor
GOALS = {"houses": (0.68, 0.0), "stripes": (0.9, 0.25), "tokens": (0.95, 0.5)}

ZERO = "        optimizer.zero_grad()\n"
EVAL = "            model.eval()\n"
DEEP = """
layers = [nn.Linear(x_train.shape[1], 96), nn.Sigmoid()]
for _ in range(9):
    layers += [nn.Linear(96, 96), nn.Sigmoid()]
model = nn.Sequential(*layers, nn.Linear(96, 1))
"""
HOUSE_MODEL = """
model = nn.Sequential(
    nn.Linear(x_train.shape[1], 96), nn.ReLU(), nn.Linear(96, 96), nn.ReLU(), nn.Linear(96, 1)
)
"""

# name: (task, seed, expected cause or None, [(old, new), ...])
SCENARIOS: dict[str, tuple[str, int, str | None, list[tuple[str, str]]]] = {
    "run01": ("houses", 11, "steps_too_large", [("lr=1e-3", "lr=1.0")]),
    "run02": (
        "houses",
        12,
        "input_scale",
        [("x_train = (x_train - mean) / std\n", ""), ("x_val = (x_val - mean) / std\n", "")],
    ),
    "run03": (
        "houses",
        13,
        "bad_data_values",
        [
            (
                "mean, std = x_train.mean(0), x_train.std(0)",
                "x_train[4321, 2] = np.log(-1.0)\nmean, std = np.nanmean(x_train, 0), np.nanstd(x_train, 0)",
            )
        ],
    ),
    "run04": ("houses", 14, "eval_input_differs", [("x_val = (x_val - mean) / std\n", "")]),
    "run05": ("houses", 15, "steps_too_small", [("lr=1e-3", "lr=2e-7")]),
    "run06": ("houses", 16, "vanishing_gradients", [(HOUSE_MODEL, DEEP)]),
    "run07": ("stripes", 17, "leftover_gradients", [(ZERO, "")]),
    "run08": ("stripes", 18, "eval_in_training_mode", [(EVAL, ""), ("nn.Dropout(0.3)", "nn.Dropout(0.85)")]),
    "run09": (
        "stripes",
        19,
        "frozen_layers",
        [("SGD(model.parameters()", "SGD(model.head.parameters()")],
    ),
    "run10": ("stripes", 20, "overfitting", [("images(3000, rng)", "images(60, rng)")]),
    "run11": (
        "tokens",
        21,
        "softmax_twice",
        [
            (
                "return self.head(self.blocks(x).mean(1))",
                "return F.softmax(self.head(self.blocks(x).mean(1)), dim=-1)",
            ),
            ("lr=2e-3", "lr=2e-4"),
        ],
    ),
    "run12": (
        "tokens",
        22,
        "labels_unrelated",
        [
            (
                "x_train, y_train = sequences(4000)",
                "x_train, y_train = sequences(300)\ny_train = y_train[torch.randperm(300)]",
            )
        ],
    ),
    "run13": ("tokens", 23, None, [("self.embed(x) + self.position", "self.embed(x)")]),
    "run14": ("houses", 24, None, [("table[order, :-1]", "table[order, 2:6]")]),
    "run15": (
        "stripes",
        25,
        None,
        [
            (
                "x_val, y_val = images(800, rng)\n",
                "x_val, y_val = images(800, rng)\nwrong = torch.rand(3000) < 0.6\ny_train[wrong] = torch.randint(0, 4, (int(wrong.sum()),))\n",
            )
        ],
    ),
    "run16": ("houses", 26, "healthy", []),
    "run17": ("stripes", 27, "healthy", []),
    "run18": ("tokens", 28, "healthy", []),
}


def script(name: str, record: bool = False) -> str:
    task, seed, _, edits = SCENARIOS[name]
    text = BASES[task].replace("SEED", str(seed))
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"{name}: expected exactly one match for {old!r}")
        text = text.replace(old, new)
    if not record:
        return text
    target, baseline = GOALS[task]
    goal = {"metric": "val_score", "better": "higher", "target": target, "baseline": baseline}
    for old, new in (
        (
            "import torch.nn.functional as F\n",
            "import torch.nn.functional as F\n\nfrom hypotrek.recorder import Recorder\n",
        ),
        (
            '\nwith open("log.csv"',
            f'\nrec = Recorder("recorded", goal={goal!r})\nrec.watch(model, optimizer)\nwith open("log.csv"',
        ),
        (
            '            log.writerow([step, loss.item(), "", ""])\n',
            '            log.writerow([step, loss.item(), "", ""])\n            rec.log(step, train_loss=loss.item())\n',
        ),
        (
            '            log.writerow([step, "", val_loss, score])\n',
            '            log.writerow([step, "", val_loss, score])\n            rec.log(step, val_loss=val_loss, val_score=score)\nrec.finish()\n',
        ),
    ):
        if text.count(old) != 1:
            raise ValueError(f"cannot add the recorder: {old!r}")
        text = text.replace(old, new)
    return text
