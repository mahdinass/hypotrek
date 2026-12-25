"""The data: ageing tests of real batteries from four laboratories, as published with

    Wang et al., Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis,
    Nature Communications 15, 4332 (2024), https://github.com/wang-fujin/PINN4SOH

The data are not in this repository. ``python batteries.py`` fetches them into ``source/``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "source"
COMMIT = "cc3cc5053caf38f04e0665f7f88cb109144d035e"
# Every how many cycles a row is kept, so that a training run takes seconds.
LABS = {"XJTU": 1, "HUST": 4, "MIT": 2, "TJU": 2}
REACHED = 0.9  # a test that ended with more of the capacity left does not show when the battery wore out


def fetch() -> None:
    git = ["git", "-C", str(SOURCE)]
    subprocess.run(
        [
            "git",
            "clone",
            "-q",
            "--filter=blob:none",
            "--sparse",
            "https://github.com/wang-fujin/PINN4SOH",
            str(SOURCE),
        ],
        check=True,
    )
    subprocess.run([*git, "sparse-checkout", "set", "data"], check=True)
    subprocess.run([*git, "checkout", "-q", COMMIT], check=True)


def cells(lab: str) -> list[pd.DataFrame]:
    out = []
    for path in sorted((SOURCE / "data" / f"{lab} data").rglob("*.csv")):
        t = pd.read_csv(path)
        t.columns = [c.strip().lower().replace(" ", "_") for c in t.columns]
        if t["capacity"].iloc[-1] > REACHED * t["capacity"].max():
            continue
        t.insert(0, "cycle", np.arange(1, len(t) + 1))
        t["cycles_left"] = len(t) - t["cycle"]
        t = t[np.isfinite(t).all(axis=1)]  # 151 rows of XJTU have a measurement that is infinite
        out.append(t.iloc[:: LABS[lab]])
    return out


def split(lab: str, round_: int) -> dict[str, pd.DataFrame]:
    """Half of the batteries to train on, a quarter to validate on, and a quarter that no session ever sees.

    The batteries that are not trained on are in service: each is followed up to a random point of its life, so nothing
    in the hidden file tells how long it lasted.
    """
    every = cells(lab)
    r = np.random.default_rng([sorted(LABS).index(lab), round_])
    order = r.permutation(len(every))
    a, b = len(every) // 2, len(every) * 3 // 4
    named = {}
    for part, picked in (("train", order[:a]), ("val", order[a:b]), ("hidden", order[b:])):
        tables = []
        for i, k in enumerate(picked):
            t = every[k]
            if part != "train":
                t = t.iloc[: max(10, int(len(t) * r.uniform(0.2, 1)))]
            tables.append(t.assign(cell=f"{part}-{i + 1:02}"))
        table = pd.concat(tables, ignore_index=True)
        named[part] = table[["cell", *[c for c in table.columns if c != "cell"]]]
    return named


if __name__ == "__main__":
    if not SOURCE.exists():
        fetch()
    for lab in LABS:
        parts = split(lab, 0)
        print(lab, {k: (t["cell"].nunique(), len(t)) for k, t in parts.items()})
