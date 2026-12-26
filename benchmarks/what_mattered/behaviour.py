"""What does undoing a change do to the batteries, beyond the overall error? Reads what rerun.py kept.

usage: behaviour.py RERUN_DIR OUT_DIR

Writes table.csv (a row per version and set of batteries), shifts.csv (how far each battery's prediction moves), pairs.csv
(how alike two changes are, and what happens without both) and summary.json. All differences are "without the change" minus
"final", so a positive loss means that the change helped. Differences are taken seed by seed, and "se" is over seeds.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

FIRST = 5000
TAIL = 0.2
# The same kind of change in different models. The others have no counterpart.
KINDS = {
    "loss": ["HUST loss", "MIT loss", "TJU loss"],
    "target scale": ["HUST y_scale", "MIT scale_target", "TJU y_scale"],
    "battery weight": ["HUST cell_weight", "MIT cell_weight", "TJU cell_weight"],
    "averaging models": ["HUST members", "MIT models", "TJU n_models"],
    "smoothing": ["HUST smooth", "MIT history", "TJU smooth"],
    "against first charges": ["HUST drop", "MIT baseline", "TJU baseline_rows"],
    "cycle number": ["HUST cycle", "MIT cycle_input"],
    "trend": ["HUST slopes", "MIT trend"],
    "epochs": ["MIT epochs", "TJU epochs"],
    "cosine": ["MIT cosine", "TJU cosine"],
    "width": ["MIT width", "TJU width"],
}


class Case:
    """All runs of one model. ``p[name]`` holds the predictions, a row per seed."""

    def __init__(self, folder: Path) -> None:
        self.lab = "-".join(folder.name.split("-")[:2]).removesuffix("-r1")
        self.truth = pd.read_csv(folder / "truth.csv")
        self.y = self.truth["cycles_left"].to_numpy(float)
        self.longest = pd.read_csv(folder / "tables" / "train.csv")["cycles_left"].max()
        self.names = json.loads((folder / "names.json").read_text(encoding="utf-8"))
        self.p, self.val_error = {}, {}
        for name in self.names:
            files = sorted(folder.glob(f"{name}--*.npz"))
            if files and [int(f.stem.split("--")[1]) for f in files] == [
                FIRST + i for i in range(len(files))
            ]:
                runs = [np.load(f) for f in files]
                self.p[name] = np.stack([r["predicted"] for r in runs]).astype(float)
                self.val_error[name] = [float(r["val_error"]) for r in runs]
        # Runs that another machine made, as rerun.py wrote them to errors.csv: only their overall errors are here.
        other = folder / "other_errors.csv"
        self.other = pd.read_csv(other) if other.exists() else None
        self.settings = [k for k, v in self.names.items() if len(v) == 1]
        self.parts = {}
        for part in ("val", "hidden"):
            cells = [c for c in self.truth["cell"].unique() if c.startswith(part)]
            m = np.stack([(self.truth["cell"] == c).to_numpy(float) for c in cells])
            self.parts[part] = (cells, m / m.sum(1, keepdims=True))

    def off(self, name: str, part: str) -> np.ndarray:
        """Mean absolute error, seeds by batteries."""
        return np.abs(self.p[name] - self.y) @ self.parts[part][1].T

    def shift(
        self, name: str, part: str, seeds: slice = slice(None), base: slice | None = None
    ) -> np.ndarray:
        """How far the mean prediction for each battery moves without the change."""
        w = self.parts[part][1].T
        return (self.p[name][seeds] @ w).mean(0) - (
            self.p["final"][seeds if base is None else base] @ w
        ).mean(0)

    def overall(self, name: str, part: str, n: int, other: bool) -> np.ndarray:
        """The overall error of the first n seeds, all from the same machine."""
        if other:
            t = self.other[self.other["undone"] == name].sort_values("seed")
            return t[part].to_numpy()[:n]
        return self.off(name, part)[:n].mean(1)


def paired(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = a - b[: len(a)]
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def tail_body(e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean error of the worst fifth of the batteries in each run, and of the others."""
    k = math.ceil(TAIL * e.shape[1])
    s = np.sort(e, axis=1)
    return s[:, -k:].mean(1), s[:, :-k].mean(1)


def spread(p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Per seed: how far its predictions lie from the mean of the other seeds, averaged over batteries."""
    n = len(p)
    others = (p.sum(0) - p) / (n - 1)
    return (np.abs(p - others) @ w.T).mean(1)


def row(c: Case, name: str, part: str) -> dict:
    e, f = c.off(name, part), c.off("final", part)
    n = len(e)
    whole = float(c.off("start", part).mean() - f.mean())
    (t, b), (tf, bf) = tail_body(e), tail_body(f)
    worst = np.argsort(e.mean(0) + f.mean(0))[-math.ceil(TAIL * e.shape[1]) :]
    rest = np.setdiff1d(np.arange(e.shape[1]), worst)
    w = c.parts[part][1]
    inside = w.sum(0) > 0
    p = c.p[name][:, inside]
    out = {"model": c.lab, "batteries": part, "without": name, "seeds": n, "whole": round(whole, 2)}
    out["error"] = e.mean()
    pairs = {
        "loss": (e.mean(1), f.mean(1)),
        "tail_loss": (t, tf),
        "body_loss": (b, bf),
        "same_worst_loss": (e[:, worst].mean(1), f[:, worst].mean(1)),
        "same_rest_loss": (e[:, rest].mean(1), f[:, rest].mean(1)),
    }
    for k, (x, y) in pairs.items():
        out[k], out[k + "_se"] = paired(x, y)
    out["tail_loss_relative"] = out["tail_loss"] / tf[:n].mean()
    out["body_loss_relative"] = out["body_loss"] / bf[:n].mean()
    extra = (t / tf[:n].mean() - tf[:n] / tf[:n].mean()) - (b / bf[:n].mean() - bf[:n] / bf[:n].mean())
    out["tail_minus_body_relative"] = extra.mean()
    out["tail_minus_body_relative_se"] = extra.std(ddof=1) / math.sqrt(n)
    out["sd_of_error"], out["sd_of_error_final"] = e.mean(1).std(ddof=1), f[:n].mean(1).std(ddof=1)
    sa, sf = spread(c.p[name], w), spread(c.p["final"][:n], w)
    out["seed_spread"], out["seed_spread_final"] = sa.mean(), sf.mean()
    out["seed_spread_ratio"] = sa.mean() / sf.mean()
    out["seed_spread_ratio_log_se"] = math.hypot(
        sa.std(ddof=1) / sa.mean(), sf.std(ddof=1) / sf.mean()
    ) / math.sqrt(n)
    # How much of it depends on which batteries happen to be there: draw the batteries again, 2000 times.
    r = np.random.default_rng(0)
    me, mf = e.mean(0), f[:n].mean(0)
    draws = r.integers(0, len(me), (2000, len(me)))
    (dt, db), (dtf, dbf) = tail_body(me[draws]), tail_body(mf[draws])
    out["loss_battery_se"] = (me[draws] - mf[draws]).mean(1).std()
    out["tail_minus_body_relative_battery_se"] = ((dt - dtf) / dtf - (db - dbf) / dbf).std()
    bias = ((c.p[name] - c.y) @ w.T).mean(1), ((c.p["final"] - c.y) @ w.T).mean(1)
    out["bias_shift"], out["bias_shift_se"] = paired(*bias)
    out["blowups_per_run"] = ((p > 1.5 * c.longest) | (p < -0.1 * c.longest)).sum() / n
    out["negative_rows_per_run"] = (p < 0).sum() / n
    out["largest_miss"] = np.abs(p - c.y[inside]).max()
    if n >= 4:
        h = n // 2
        a, b2 = c.shift(name, part, slice(0, h)), c.shift(name, part, slice(h, n))
        out["shift_size"] = np.abs(c.shift(name, part, slice(0, n))).mean()
        out["shift_repeats"] = np.corrcoef(a, b2)[0, 1]
        out["loss_profile_repeats"] = np.corrcoef(
            e[:h].mean(0) - f[:h].mean(0), e[h:].mean(0) - f[h:n].mean(0)
        )[0, 1]
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / math.sqrt((a @ a) * (b @ b)))


def pair(c: Case, a: str, b: str) -> dict | None:
    name = "+".join(sorted((a, b)))
    other = c.other is not None and name in set(c.other["undone"])
    if not other and name not in c.p:
        return None
    n = int((c.other["undone"] == name).sum()) if other else len(c.p[name])
    if n < 3:
        return None
    out = {"model": c.lab, "a": a, "b": b, "seeds": n}
    # Overlap from seeds that the interaction does not use, and each change against its own half of the final runs.
    late, mid, last = slice(5, 10), slice(5, 7), slice(7, 10)
    for part in ("val", "hidden"):
        x, y = c.shift(a, part, late, mid), c.shift(b, part, late, last)
        out[f"overlap_{part}"], out[f"overlap_centred_{part}"] = cosine(x, y), float(np.corrcoef(x, y)[0, 1])
        whole = c.off("start", part).mean() - c.off("final", part).mean()
        e = {k: c.overall(k, part, n, other) for k in ("final", a, b, name)}
        d = (e[name] - e[a] - e[b] + e["final"]) / whole
        out[f"interaction_{part}"], out[f"interaction_{part}_se"] = d.mean(), d.std(ddof=1) / math.sqrt(n)
        for k, v in (("loss_a", a), ("loss_b", b), ("loss_both", name)):
            out[f"{k}_{part}"] = (e[v] - e["final"]).mean() / whole
    return out


def main() -> None:
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    cases = [Case(f) for f in sorted(source.iterdir()) if (f / "names.json").exists()]
    cases = [c for c in cases if len(c.p.get("start", [])) > 1]
    rows, shifts, pairs = [], [], []
    for c in cases:
        groups = [k for k, v in c.names.items() if k in c.p and len(v) > 2 and k != "start"]
        for part in c.parts:
            for name in [*c.settings, *groups, "start"]:
                if name in c.p and len(c.p[name]) > 1:
                    rows.append(row(c, name, part))
                    d = c.shift(name, part, slice(0, len(c.p[name])))
                    shifts += [
                        {"model": c.lab, "without": name, "battery": k, "shift": round(x, 2)}
                        for k, x in zip(c.parts[part][0], d)
                    ]
        pairs += [x for a, b in itertools.combinations(sorted(c.settings), 2) if (x := pair(c, a, b))]
    pd.DataFrame(rows).round(4).to_csv(out / "table.csv", index=False)
    pd.DataFrame(shifts).to_csv(out / "shifts.csv", index=False)
    pd.DataFrame(pairs).round(4).to_csv(out / "pairs.csv", index=False)
    print(len(rows), len(shifts), len(pairs))


if __name__ == "__main__":
    main()
