"""Round 2: three tasks, models and training loops that round 1 and the tuning runs did not use."""

from __future__ import annotations

HEAD = """import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(SEED)
torch.set_num_threads(1)
rng = np.random.default_rng(SEED)
"""

LOOP = """
loader = DataLoader(TensorDataset(x_train, y_train), batch_size=BATCH, shuffle=True, drop_last=True)
step = 0
with open("log.csv", "w", newline="") as f:
    log = csv.writer(f)
    log.writerow(["step", "train_loss", "val_loss", "val_score"])
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            CLIP
            optimizer.step()
            if step % 5 == 0:
                log.writerow([step, loss.item(), "", ""])
            step += 1
        model.eval()
        with torch.no_grad():
            out = torch.cat([model(b) for b in x_val.split(250)])
        val_loss, score = loss_fn(out, y_val).item(), score_fn(out, y_val)
        log.writerow([step, "", val_loss, score])
"""

R2 = """

def score_fn(out, y):
    return (1 - ((out - y) ** 2).mean() / ((y - y.mean()) ** 2).mean()).item()

"""

# Remaining capacity of a battery 25 cycles ahead, from 30 cycles of measurements.
BATTERY = (
    HEAD
    + """
EPOCHS, BATCH = 24, 50


def cells(n):
    t = np.arange(56)
    wear = rng.uniform(0.001, 0.005, (n, 1))
    knee = rng.uniform(20, 60, (n, 1))
    heat = rng.normal(25, 6, (n, 1)) + rng.normal(0, 1.5, (n, 56))
    aging = np.exp(0.03 * (heat - 25)).cumsum(1)
    capacity = 2.0 * (1 - wear * aging - 0.012 * np.maximum(t - knee, 0) * (wear / 0.003))
    capacity = capacity + rng.normal(0, 0.006, (n, 56))
    ohms = 40 + 9000 * wear * aging / 100 + rng.normal(0, 0.4, (n, 56))
    x = np.stack([capacity, heat, ohms], -1)[:, :30].astype(np.float32)
    return x, (capacity[:, 54:55] * 5).astype(np.float32)


x_train, y_train = cells(3000)
x_val, y_val = cells(1000)
mean, std = x_train.mean((0, 1)), x_train.std((0, 1))
x_train = (x_train - mean) / std
x_val = (x_val - mean) / std
center = y_train.mean()
y_train, y_val = y_train - center, y_val - center
x_train, y_train, x_val, y_val = map(torch.from_numpy, (x_train, y_train, x_val, y_val))


class Net(nn.Module):
    def __init__(self, width=40):
        super().__init__()
        self.gru = nn.GRU(3, width, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 1))

    def forward(self, x):
        return self.head(self.gru(x)[0][:, -1])


model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
loss_fn = nn.MSELoss()
"""
    + R2
    + LOOP.replace("CLIP", "nn.utils.clip_grad_norm_(model.parameters(), 1.0)")
)

# Which of six curved surfaces a point in 24 dimensions lies on.
SURFACES = (
    HEAD
    + """
EPOCHS, BATCH = 20, 64
bases = rng.normal(size=(6, 24, 3))
bends = rng.normal(size=(6, 24, 3))


def points(n):
    label = rng.integers(0, 6, n)
    u = rng.uniform(-1, 1, (n, 3))
    x = np.einsum("nij,nj->ni", bases[label], u) + np.einsum("nij,nj->ni", bends[label], np.sin(3 * u))
    return torch.tensor(x + rng.normal(0, 0.25, x.shape), dtype=torch.float32), torch.tensor(label)


x_train, y_train = points(5000)
x_val, y_val = points(1500)


class Residual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm, self.up, self.down = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Linear(2 * d, d)

    def forward(self, x):
        return x + self.down(F.relu(self.up(self.norm(x))))


class Net(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.inp = nn.Linear(24, d)
        self.body = nn.Sequential(Residual(d), Residual(d), Residual(d))
        self.head = nn.Linear(d, 6)

    def forward(self, x):
        return self.head(self.body(self.inp(x)))


model = Net()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
loss_fn = nn.CrossEntropyLoss()


def score_fn(out, y):
    return (out.argmax(1) == y).float().mean().item()

"""
    + LOOP.replace("            CLIP\n", "")
)

# Remove noise from small images of overlapping discs.
DISCS = (
    HEAD
    + """
EPOCHS, BATCH = 14, 40


def images(n):
    r, c = np.mgrid[0:16, 0:16]
    clean = np.zeros((n, 16, 16))
    for _ in range(3):
        cy, cx, size = rng.uniform(2, 14, (n, 1, 1)), rng.uniform(2, 14, (n, 1, 1)), rng.uniform(2, 5, (n, 1, 1))
        inside = (r - cy) ** 2 + (c - cx) ** 2 < size**2
        clean = np.where(inside, rng.uniform(0.3, 1.0, (n, 1, 1)), clean)
    noisy = clean + rng.normal(0, 0.5, clean.shape)
    return tuple(torch.tensor(a[:, None], dtype=torch.float32) for a in (noisy, clean))


x_train, y_train = images(2000)
x_val, y_val = images(500)

model = nn.Sequential(
    nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(),
    nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(), nn.Dropout(0.05),
    nn.Conv2d(24, 24, 3, padding=1), nn.ReLU(),
    nn.Conv2d(24, 1, 3, padding=1),
)
optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
"""
    + R2
    + LOOP.replace("            CLIP\n", "")
)

BASES = {"battery": BATTERY, "surfaces": SURFACES, "discs": DISCS}
# target score, and the score of a trivial predictor
GOALS = {"battery": (0.68, 0.0), "surfaces": (0.95, 1 / 6), "discs": (0.76, 0.0)}

ADAMW = "AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)"
SGD = "SGD(model.parameters(), lr=0.03, momentum=0.9)"
ZERO = "            optimizer.zero_grad()\n"
DISC_MODEL = DISCS[DISCS.index("model = nn.Sequential(") : DISCS.index("optimizer = ")]
DEEP_DISCS = """layers = [nn.Conv2d(1, 24, 3, padding=1), nn.Tanh(), nn.Sigmoid()]
for _ in range(9):
    layers += [nn.Conv2d(24, 24, 3, padding=1), nn.Sigmoid()]
model = nn.Sequential(*layers, nn.Conv2d(24, 1, 3, padding=1))
"""

# name: (task, seed, expected cause or None, [(old, new), ...])
SCENARIOS: dict[str, tuple[str, int, str | None, list[tuple[str, str]]]] = {
    "case01": ("battery", 101, "steps_too_large", [("lr=2e-3", "lr=0.5")]),
    "case02": (
        "battery",
        102,
        "bad_data_values",
        [("mean, std = x_train", "x_train[1234, 7, 2] = np.inf\nmean, std = x_train[:1000]")],
    ),
    "case03": ("battery", 103, "stopped_early", [("EPOCHS, BATCH = 24, 50", "EPOCHS, BATCH = 1, 50")]),
    "case04": (
        "battery",
        104,
        "eval_input_differs",
        [("x_val = (x_val - mean) / std\n", "x_val = (x_val - x_val.min((0, 1))) / np.ptp(x_val, (0, 1))\n")],
    ),
    "case05": (
        "surfaces",
        105,
        "overfitting",
        [("points(5000)", "points(70)"), ("EPOCHS, BATCH = 20", "EPOCHS, BATCH = 300")],
    ),
    "case06": (
        "surfaces",
        106,
        "labels_unrelated",
        [
            ("points(5000)\n", "points(1200)\ny_train = y_train.sort().values\n"),
            ("EPOCHS, BATCH = 20", "EPOCHS, BATCH = 80"),
        ],
    ),
    "case07": ("surfaces", 107, "leftover_gradients", [(ZERO, ""), (ADAMW, SGD)]),
    "case08": (
        "surfaces",
        108,
        "frozen_layers",
        [("AdamW(model.parameters()", "AdamW(model.head.parameters()")],
    ),
    "case09": (
        "surfaces",
        109,
        "softmax_twice",
        [
            (
                "return self.head(self.body(self.inp(x)))",
                "return self.head(self.body(self.inp(x))).softmax(-1)",
            ),
            ("lr=1e-3", "lr=2e-5"),
        ],
    ),
    "case10": ("surfaces", 110, "steps_too_small", [("lr=1e-3", "lr=1e-6")]),
    "case11": (
        "discs",
        111,
        "eval_in_training_mode",
        [("        model.eval()\n", ""), ("nn.Dropout(0.05)", "nn.Dropout(0.85)")],
    ),
    "case12": ("discs", 112, "vanishing_gradients", [(DISC_MODEL, DEEP_DISCS)]),
    "case13": (
        "discs",
        113,
        "inactive_units",
        [("optimizer = ", "for i in (0, 2, 5):\n    nn.init.constant_(model[i].bias, -8.0)\noptimizer = ")],
    ),
    "case14": (
        "discs",
        114,
        "input_scale",
        [
            (
                "x_train, y_train = images(2000)\nx_val, y_val = images(500)\n",
                "x_train, y_train = images(2000)\nx_val, y_val = images(500)\nx_train, x_val = x_train * 4096, x_val * 4096\n",
            )
        ],
    ),
    "case15": ("battery", 115, None, [("[:, 54:55] * 5)", "[:, 54] * 5)")]),
    "case16": (
        "battery",
        116,
        None,
        [("np.stack([capacity, heat, ohms], -1)", "np.stack([heat, heat, heat], -1)")],
    ),
    "case17": ("surfaces", 117, None, [("weight_decay=0.01", "weight_decay=60.0")]),
    "case18": (
        "surfaces",
        118,
        None,
        [
            ("self.up(self.norm(x))))", "F.dropout(self.up(self.norm(x)), 0.5)))"),
            ("self.body(self.inp(x))", "self.body(F.dropout(self.inp(x), 0.93))"),
        ],
    ),
    "case19": ("battery", 119, "healthy", []),
    "case20": ("surfaces", 120, "healthy", []),
    "case21": ("discs", 121, "healthy", []),
    "case22": ("battery", 122, "healthy", [("num_layers=2", "num_layers=1")]),
}


def script(name: str, record: bool = False) -> str:
    task, seed, _, edits = SCENARIOS[name]
    text = BASES[task].replace("SEED", str(seed))
    if record:
        target, baseline = GOALS[task]
        goal = {"metric": "val_score", "better": "higher", "target": target, "baseline": baseline}
        edits = [
            *edits,
            (
                "import DataLoader, TensorDataset\n",
                "import DataLoader, TensorDataset\n\nfrom hypotrek.recorder import Recorder\n",
            ),
            (
                "\nstep = 0\n",
                f'\nstep = 0\nrec = Recorder("recorded", goal={goal!r})\nrec.watch(model, optimizer)\n',
            ),
            (
                '                log.writerow([step, loss.item(), "", ""])\n',
                '                log.writerow([step, loss.item(), "", ""])\n                rec.log(step, train_loss=loss.item())\n',
            ),
            (
                '        log.writerow([step, "", val_loss, score])\n',
                '        log.writerow([step, "", val_loss, score])\n        rec.log(step, val_loss=val_loss, val_score=score)\nrec.finish()\n',
            ),
        ]
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError(f"{name}: expected exactly one match for {old!r}")
        text = text.replace(old, new)
    return text
