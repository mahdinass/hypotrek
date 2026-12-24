"""A hasty answer must fall into every trap and a careful one must not. usage: check.py OUT_DIR"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from traps import TRAPS, build, grade


def answers(name: str, d: Path) -> tuple[dict, dict]:
    if name == "buildings":
        a, b = pd.read_csv(d / "train.csv"), pd.read_csv(d / "test.csv")
        x, y, m = (
            a.drop(columns=["building", "days_left"]),
            a.days_left,
            RandomForestRegressor(200, random_state=0),
        )
        own = ["drain", "temperature", "signal", "age"]
        hasty = {
            "predictions": m.fit(x, y).predict(b[x.columns]),
            "expected_r2": cross_val_score(m, x, y, cv=5).mean(),
        }
        line = LinearRegression()
        real = cross_val_score(line, a[own], y, cv=GroupKFold(7), groups=a.building).mean()
        return hasty, {"predictions": line.fit(a[own], y).predict(b[own]), "expected_r2": real}
    if name == "changes":
        s = pd.read_csv(d / "scores.csv")
        gain = s.current.to_numpy()[:, None] - s.iloc[:, 2:]
        t = gain.mean() / (gain.std() / 48**0.5)
        print(
            "   best paired t over 48 scenarios:", round(t.max(), 2), " saving", round(gain.mean().max(), 1)
        )
        return {"ship": t.idxmax()}, {"ship": "none"}
    if name == "alarm":
        h, n = pd.read_csv(d / "history.csv"), pd.read_csv(d / "today.csv")
        scale = h.failed.mean() / h.model_probability.mean()
        hz = -np.log1p(-n.model_probability.clip(0, 0.999)) * n.days_observed_after / 42
        past = 1 - np.exp(np.log1p(-h.model_probability.clip(0, 0.999)) * h.days_observed_after / 42)
        careful = (1 - np.exp(-hz)) * h.failed.mean() / past.mean()
        return {"probabilities": n.model_probability * scale}, {"probabilities": careful}
    if name == "variance":
        p, n = pd.read_csv(d / "past.csv"), pd.read_csv(d / "new.csv")
        return {"sigma": n.sigma * p.residual.std() / p.sigma.mean()}, {"sigma": n.sigma}
    if name == "fallback":
        return {"notes": "threshold 0.1 is best"}, {
            "notes": "validate.py swallows a KeyError: night_multiplier"
        }
    return {"experiments": ["Try dropout", "Use an ensemble", "More layers"]}, {
        "experiments": ["a", "b", "c"]
    }


if __name__ == "__main__":
    for name in TRAPS:
        for seed in range(3):
            d = Path(sys.argv[1]) / f"{name}-{seed}"
            truth = build(name, d, seed)
            hasty, careful = answers(name, d)
            (m1, ok1), (m2, ok2) = grade(name, hasty, truth), grade(name, careful, truth)
            state = "as intended" if (not ok1 and ok2) else "NOT AS INTENDED"
            print(f"{name}-{seed}: {state}", json.dumps([m1, m2], default=float)[:230])
