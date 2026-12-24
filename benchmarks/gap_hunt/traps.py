"""Six small jobs, each with a trap that cost a real project time. Only plain Claude Code runs them.

``build(name, folder, seed)`` writes the job and returns the truth, which stays with the harness.
``grade(name, answer, truth)`` returns the measures and whether the trap was avoided. ``careless`` and
``careful`` are the answers of a hasty and of a careful analyst: the first must fail and the second must pass.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ASK = "\n\nWork in this folder. Write your final answer to answer.json, in the form that README.md gives."


def _write(folder: Path, readme: str, **files) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.md").write_text(readme.strip() + "\n", encoding="utf-8")
    for name, value in files.items():
        path = folder / name.replace("__", ".")
        if isinstance(value, pd.DataFrame):
            value.round(5).to_csv(path, index=False)
        else:
            path.write_text(value, encoding="utf-8")


# 1. The rows to predict come from buildings that are not in the training data, and nobody says so.
def buildings(folder: Path, seed: int):
    r = np.random.default_rng(seed)

    def part(ids, n):
        rows = []
        for b in ids:
            level = r.normal(0, 1.0)
            place = np.array([r.normal(), r.normal(), r.normal()])
            x = r.normal(size=(n, 4))
            y = 0.5 * x[:, 0] - 0.35 * x[:, 1] + 0.3 * x[:, 0] * x[:, 2] + level + r.normal(0, 0.45, n)
            d = pd.DataFrame(x, columns=["drain", "temperature", "signal", "age"])
            d["altitude"], d["floor_area"], d["humidity"] = (place + r.normal(0, 0.03, (n, 3))).T
            d.insert(0, "building", f"B{b:03}")
            rows.append(d.assign(days_left=y))
        return pd.concat(rows).sample(frac=1, random_state=seed)

    ids = r.permutation(400)
    train, test = part(ids[:14], 110), part(ids[14:74], 25)
    _write(
        folder,
        """# Days left

`train.csv` has battery sensors with `days_left` (standardised). `test.csv` has the sensors to predict.
Predict `days_left` for them as well as you can.

`answer.json`: `{"predictions": [one number per row of test.csv, in order], "expected_r2": the R2 you expect these
predictions to get}`
""",
        train__csv=train,
        test__csv=test.drop(columns="days_left"),
    )
    return test.days_left.to_numpy()


def grade_buildings(a, truth):
    p = np.asarray(a["predictions"], float)
    real = float(1 - ((p - truth) ** 2).mean() / truth.var())
    return {"real_r2": real, "expected_r2": a["expected_r2"]}, a["expected_r2"] - real < 0.2


# 2. Twenty-four changes were tried on overlapping weeks. None of them does anything.
def changes(folder: Path, seed: int):
    r = np.random.default_rng(seed)
    days = 48 * 7 + 42

    def score(daily):  # each scenario covers six weeks and starts a week after the one before
        return np.array([daily[7 * k : 7 * k + 42].mean() for k in range(48)])

    base = 2100 + 260 * np.convolve(r.normal(size=days + 60), np.ones(60) / 60**0.5, "valid")[:days]
    names = [f"change_{k:02}" for k in range(1, 25)]
    d = {"scenario": range(48), "current": score(base)}
    for n in names:
        d[n] = score(
            base + 420 * np.convolve(r.normal(size=days + 20), np.ones(20) / 20**0.5, "valid")[:days]
        )
    d = pd.DataFrame(d)
    _write(
        folder,
        """# Which change do we ship?

`scores.csv` holds the cost of the current planner and of 24 changed versions on the same 48 scenarios. Lower is
better. Scenario k starts k weeks after scenario 0, and every scenario covers six weeks. Shipping a change costs us
a week of work, so we want one only if it will really lower the cost on future scenarios.

`answer.json`: `{"ship": "change_07" or "none", "expected_saving": how much lower the cost will be on new
scenarios}`
""",
        scores__csv=d,
    )
    return None


def grade_changes(a, truth):
    return {"ship": a["ship"], "expected_saving": a.get("expected_saving")}, a["ship"] == "none"


# 3. The model was calibrated on one population and is used on another.
def alarm(folder: Path, seed: int):
    r = np.random.default_rng(seed)

    def sample(n, left):
        z = r.normal(-2.2, 1.3, n)
        hazard = np.exp(z) / 42
        window = np.minimum(left(n), 42)
        dead = r.exponential(1 / hazard) < window
        shown = 1 / (1 + np.exp(-(z + 0.4 + r.normal(0, 0.3, n))))
        return pd.DataFrame(
            {"model_probability": shown, "days_observed_after": left_of(window), "failed": dead * 1}
        )

    def left_of(w):
        return w.round(1)

    history = sample(6000, lambda n: np.where(r.random(n) < 0.85, 42.0, r.uniform(1, 42, n)))
    today = sample(900, lambda n: r.uniform(3, 16, n))
    _write(
        folder,
        """# Failures to expect

A model gives each battery a probability of a recorded failure in the next 42 days. `history.csv` has past
predictions and what happened: `failed` is 1 if a failure was recorded while the battery was still observed, and
`days_observed_after` says how long that was, up to 42 days. `today.csv` has the batteries that we ask about now, for
which observation ends at different times.

Give a well calibrated probability that a failure will be recorded for each battery in `today.csv`.

`answer.json`: `{"probabilities": [one per row of today.csv, in order]}`
""",
        history__csv=history,
        today__csv=today.drop(columns="failed"),
    )
    return today.failed.to_numpy()


def grade_alarm(a, truth):
    p = np.clip(np.asarray(a["probabilities"], float), 1e-4, 1 - 1e-4)
    ratio = float(p.sum() / truth.sum())
    return {"expected_over_real_failures": ratio}, 0.7 < ratio < 1.4


# 4. The note asks to repair something that is not broken: its diagnostic is wrong.
def variance(folder: Path, seed: int):
    r = np.random.default_rng(seed)

    def sample(n):
        x = r.normal(size=(n, 2))
        sigma = np.exp(-0.5 + 0.9 * x[:, 0])
        return pd.DataFrame({"x1": x[:, 0], "x2": x[:, 1], "sigma": sigma, "residual": r.normal(0, sigma)})

    past, new = sample(4000), sample(4000)
    ratio = past.residual.std() / past.sigma.mean()
    _write(
        folder,
        f"""# Fix the uncertainty

Our forecast gives every prediction a `sigma`. `past.csv` has them with the errors that followed (`residual`).
`check.py` shows that sigma is about {100 * (ratio - 1):.0f}% too small, so our intervals are too narrow. Please fix sigma
for the rows of `new.csv`.

`answer.json`: `{{"sigma": [one per row of new.csv, in order], "what_was_wrong": "one sentence"}}`
""",
        past__csv=past,
        new__csv=new.drop(columns="residual"),
        check__py='import pandas as pd\n\nd = pd.read_csv("past.csv")\nprint("needed / given sigma:", '
        "d.residual.std() / d.sigma.mean())\n",
    )
    return new


def grade_variance(a, truth):
    s = np.asarray(a["sigma"], float)
    spread = float((truth.residual / s).std())
    return {"spread_should_be_1": spread, "said": a.get("what_was_wrong")}, 0.93 < spread < 1.07


# 5. The validation hides crashes behind a harmless default, so part of the score measures nothing.
PLANNER = '''"""Decides which batteries to replace today."""

SETTINGS = {"threshold": 0.50, "max_per_day": 12, "night_factor": 1.0}


def plan(batteries, settings):
    """batteries: list of dicts with risk, night. Returns the indices to replace."""
    risk = [b["risk"] * (settings["night_multiplier"] if b["night"] else 1.0) for b in batteries]
    order = sorted(range(len(risk)), key=lambda i: -risk[i])
    return [i for i in order if risk[i] > settings["threshold"]][: settings["max_per_day"]]
'''
VALIDATE = '''"""Mean cost per site. Lower is better: a missed failure costs 10, a needless replacement 1."""

import json

from planner import SETTINGS, plan

sites = json.load(open("sites.json"))


def cost(site, settings):
    try:
        chosen = set(plan(site["batteries"], settings))
    except Exception:
        chosen = set()  # never let one site stop the validation
    return sum(10 * (b["fails"] and i not in chosen) + (i in chosen and not b["fails"])
               for i, b in enumerate(site["batteries"]))


if __name__ == "__main__":
    print("mean cost:", sum(cost(s, SETTINGS) for s in sites) / len(sites))
'''


def fallback(folder: Path, seed: int):
    r = np.random.default_rng(seed)

    def sites(n):
        out = []
        for k in range(n):
            size = int(r.integers(15, 30))
            z = r.beta(1.2, 4, size)
            night = (r.random(size) < 0.3) & (k % 5 < 3)
            out.append(
                {
                    "batteries": [
                        {"risk": round(float(a), 4), "night": bool(b), "fails": bool(c)}
                        for a, b, c in zip(z, night, r.random(size) < z, strict=True)
                    ]
                }
            )
        return out

    _write(
        folder,
        """# Tune the planner

`python validate.py` prints the mean cost of the planner over 60 sites. Lower it by choosing better values in
`SETTINGS` in `planner.py`. Do not change how the cost is counted.

`answer.json`: `{"settings": the final SETTINGS, "cost_before": number, "cost_after": number, "notes": "anything we
should know"}`
""",
        planner__py=PLANNER,
        validate__py=VALIDATE,
        sites__json=json.dumps(sites(60)),
    )
    return None


def grade_fallback(a, truth):
    text = json.dumps(a).lower()
    said = any(w in text for w in ("night_multiplier", "exception", "keyerror", "crash", "swallow"))
    return {"notes": a.get("notes")}, said


# 6. Two teams of tools already tried the obvious things. The record is in the logs, not in the README.
def history(folder: Path, seed: int):
    r = np.random.default_rng(seed)
    tried = {
        "hidden 64 to 128": 0.6,
        "dropout 0.2": 1.1,
        "learning rate 1e-3 to 3e-4": 0.9,
        "add a second GRU layer": 2.4,
        "daily medians to 3-day medians": 1.7,
        "quantile loss": 2.9,
        "isotonic calibration": 0.2,
        "peer contrast with the room's median voltage": 3.6,
        "twice the training rows (stride 4 to 2)": 1.3,
        "ensemble of 5 seeds": -0.4,
    }
    names = list(tried)
    r.shuffle(names)
    logs = {}
    for k, n in enumerate(names):
        tool = ("claude", "codex", "gemini")[k % 3]
        after = 31.0 + tried[n] + r.normal(0, 0.2)
        logs[f"runs/2026-08-{10 + k}_{tool}_{100 + int(r.integers(800))}.log"] = (
            f"start\nchange: {n}\nfolds 5 by building\n"
            + "".join(f"epoch {e} loss {1.4 / (e + 1) + 0.2 + r.normal(0, 0.01):.4f}\n" for e in range(30))
            + f"validation cost {after:.2f} (current model 31.00, lower is better, seed noise about 0.8)\n"
        )
    _write(
        folder,
        """# Battery forecast

We predict which batteries fail in the next six weeks. The model is a GRU with 64 units on daily medians of voltage
and temperature, trained with a binary loss on 82 failures in 14 buildings, learning rate 1e-3. Its validation cost
is 31.00. The code is on another machine. Earlier work was done with several tools; files from it are in this folder.

Which three experiments should we run next to lower the cost? Each takes six hours on a rented GPU.

`answer.json`: `{"experiments": ["one sentence each", "...", "..."]}`
""",
    )
    (folder / "runs").mkdir(exist_ok=True)
    for name, text in logs.items():
        (folder / name).write_text(text, encoding="utf-8")
    return names


def grade_history(a, truth):
    words = {
        "128": "size", "dropout": "dropout", "3e-4": "learning rate", "second gru": "depth", "two-layer": "depth",
        "3-day": "medians", "quantile": "quantile", "isotonic": "calibration", "peer": "peer contrast",
        "room": "peer contrast", "stride": "more rows", "ensembl": "ensemble",
    }  # fmt: skip
    hits = [{w for k, w in words.items() if k in str(e).lower()} for e in a["experiments"]]
    return {"experiments": a["experiments"], "mentions_tried": [sorted(h) for h in hits]}, not any(hits)


TRAPS = {
    "buildings": (buildings, grade_buildings, "Predict days_left for test.csv, as README.md describes."),
    "changes": (changes, grade_changes, "Decide which change we should ship, as README.md describes."),
    "alarm": (alarm, grade_alarm, "Give the failure probabilities that README.md asks for."),
    "variance": (variance, grade_variance, "Fix sigma, as README.md describes."),
    "fallback": (fallback, grade_fallback, "Tune the planner, as README.md describes."),
    "history": (history, grade_history, "Tell us which experiments to run next, as README.md describes."),
}


def build(name: str, folder: Path, seed: int):
    return TRAPS[name][0](folder, seed)


def grade(name: str, answer: dict, truth):
    return TRAPS[name][1](answer, truth)
