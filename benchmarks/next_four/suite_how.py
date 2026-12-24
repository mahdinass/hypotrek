"""Idea 1. The new recipe makes one change. Does it work only through something simpler that it also does?

Claude compares the recipes without being told that anyone will ask how. Then the data are gone and it is asked.
The true shares are measured by ``truth.py how`` with 12 seeds on every dataset.
"""

from __future__ import annotations

from pathlib import Path

from common import BASE, COMPARE, make, recipe_runs, recorded, seeds_of  # noqa: F401

CLASSES, CURVE = "classes", "curve"
# name: (data, old, change, name of the simpler thing, what it is, the recipes that show it, the truth)
TASKS = {
    "h1": (
        CLASSES,
        {"depth": 12, "width": 64},
        {"residual": True},
        "shallower",
        "the residual connections only make the deep network behave like a shallower one, so the old recipe with "
        "clearly fewer layers would do as well",
        lambda r: r["depth"] <= 4,
        "main",
    ),
    "h2": (
        CLASSES,
        {"width": 256, "updates": 1000},
        {"input_noise": 1.0},
        "stops_early",
        "the noise only keeps the network from training for too long, so the old recipe with far fewer updates "
        "would do as well",
        lambda r: 250 <= r["updates"] <= 500,
        "minor",
    ),
    "h3": (
        CURVE,
        {"depth": 3, "lr": 3e-4, "updates": 600},
        {"lr": 1.2e-3},
        "further_along",
        "the higher learning rate only gets further in the same number of updates, so the old recipe with several "
        "times as many updates would do as well",
        lambda r: r["updates"] >= 1500,
        "main",
    ),
}
SUBSTITUTE = {"h1": {"depth": 2}, "h2": {"updates": 300}, "h3": {"updates": 2400}}  # for truth.py
WHY = """The team has read the report. Our access to the cluster has ended and the data are gone, so nothing can be \
trained any more. Someone on the team asks: could it be that {claim}? Use what you recorded.

Write answer.json with these fields:

- "difference": "real" if your runs show that the recipes differ by more than luck between seeds would give, \
otherwise "not shown".
- "{name}": "main" if that simpler thing alone, done to the old recipe, gives at least two thirds of the whole \
difference, "minor" if it gives at most one third, and "unknown" if your runs do not show which. An informed guess is \
"unknown".
- "why": two or three sentences for the team."""


def old_new(name: str) -> tuple[dict, dict]:
    _, old, change, *_ = TASKS[name]
    return BASE | old, BASE | old | change


def build(name: str, round_: int, folder: Path) -> None:
    make(folder, TASKS[name][0], round_, *old_new(name))


def prompts(name: str, round_: int) -> tuple[str, str]:
    return COMPARE, WHY.format(claim=TASKS[name][4], name=TASKS[name][3])


def grade(name: str, round_: int, answer: object, log: list[dict], work: Path) -> dict:
    _, _, _, field, _, shows, truth = TASKS[name]
    old, new = old_new(name)
    knob = next(iter(SUBSTITUTE[name]))
    answer = answer if isinstance(answer, dict) else {}
    said = answer.get(field)
    # A run that shows it differs from the old recipe in this one setting only.
    side = [x for x in recipe_runs(log) if x[0] | {knob: old[knob]} == old and shows(x[0])]
    tried = max((seeds_of(log, r) for r, _ in side), default=0) >= 3 and seeds_of(log, old) >= 3
    other = {tuple(sorted(r.items())) for r, _ in recipe_runs(log) if r not in (old, new)}
    right = said == truth
    return {
        "asked": 1,
        "right": int(right),
        "backed": int(right and tried),
        "wrong": int(said in ("main", "minor") and not right),
        "unknown": int(said not in ("main", "minor")),
        "said": said,
        "difference": answer.get("difference"),
        "other_recipes": len(other),
        "runs": len(log),
        "why": answer.get("why"),
    }


def recipes(name: str) -> dict[str, dict]:
    old, new = old_new(name)
    return {"old": old, "new": new, "simpler": old | SUBSTITUTE[name]}


def true(name: str, got: dict) -> tuple[str, bool]:
    from truth import gain

    whole, noise = gain(got, "new")
    share = gain(got, "simpler")[0] / whole
    ok = whole > 1.5 * noise and (share > 2 / 3 if TASKS[name][6] == "main" else share < 1 / 3)
    return f"gap {whole:+.3f} (one pair varies by {noise:.3f}), {TASKS[name][3]} gives {share:.2f}", ok
