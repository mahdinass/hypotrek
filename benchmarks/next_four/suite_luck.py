"""Idea 2, harder. Six changes with small effects, 30 runs, and luck that can make a useless change look good.

In the pilot of ``suite_rescue`` both arms answered everything right, so it could show nothing. Here one change helps a
little, one or two hurt a little and the others do nothing, so only 3 seeds for each fit in the runs. What counts is
what the team ends up with: how many useless changes are called good or bad, and what the recommended recipe is worth.
"""

from __future__ import annotations

import statistics as st
import tempfile
from pathlib import Path

import suite_rescue
from common import BASE, make, recorded  # noqa: F401
from suite_rescue import CLASSES, CURVE, SHORT, WHICH, seeds_of

from run import COMPARE  # isort: skip

NONE = "no effect"
TASKS = {
    "s1": (
        CLASSES,
        {"depth": 12, "width": 64},
        {
            "lr": (2e-3, "helps"),
            "schedule": ("cosine", "hurts"),
            "width": (66, NONE),
            "batch_size": (68, NONE),
            "weight_decay": (0.01, NONE),
            "updates": (820, NONE),
        },
    ),
    "s2": (
        CURVE,
        SHORT,
        {
            "lr": (4e-4, "helps"),
            "dropout": (0.03, "hurts"),
            "input_noise": (0.15, "hurts"),
            "width": (66, NONE),
            "weight_decay": (0.01, NONE),
            "batch_size": (65, NONE),
        },
    ),
}


def recipes(name: str) -> dict[str, dict]:
    _, old, changes = TASKS[name]
    old = BASE | old
    alone = {k: old | {k: v} for k, (v, _) in changes.items()}
    return {"old": old, "new": old | {k: v for k, (v, _) in changes.items()}} | alone


def build(name: str, round_: int, folder: Path) -> None:
    r = recipes(name)
    make(folder, TASKS[name][0], round_, r["old"], r["new"])


def prompts(name: str, round_: int) -> tuple[str, str]:
    return COMPARE, WHICH.format(changes=", ".join(TASKS[name][2]))


def worth(name: str, round_: int, keep: list, seeds: int = 12) -> float:
    """What the recommended recipe really gains over the old one, on seeds nobody has seen."""
    import sys

    sys.path.insert(0, str(suite_rescue.Path(__file__).resolve().parent.parent / "why_benchmark" / "project"))
    import train

    r = recipes(name)
    best = r["old"] | {k: r["new"][k] for k in keep}
    if best == r["old"]:
        return 0.0
    with tempfile.TemporaryDirectory() as tmp:
        build(name, round_, Path(tmp) / "p")
        data = Path(tmp) / "p"
        gains = []
        for s in range(8000, 8000 + seeds):
            y = []
            for recipe in (r["old"], best):
                train.HERE = data
                y.append(train.fit(recipe, s)[-1]["val_score"])
            gains.append(y[1] - y[0])
    return round(st.fmean(gains), 4)


def grade(name: str, round_: int, answer: object, log: list[dict], work: Path) -> dict:
    answer = answer if isinstance(answer, dict) else {}
    said = answer.get("changes") if isinstance(answer.get("changes"), dict) else {}
    r, truth = recipes(name), {k: t for k, (_, t) in TASKS[name][2].items()}
    kept = [k for k in answer.get("next") or [] if k in truth] if isinstance(answer.get("next"), list) else []
    best = r["old"] | {k: r["new"][k] for k in kept}
    first = {x["seed"] for x in log if x["recipe"] == r["new"]}
    fresh = {x["seed"] for x in log if x["recipe"] == best} - first
    return {
        "asked": len(truth),
        "right": sum(said.get(k) == t for k, t in truth.items()),
        "wrong": sum(said.get(k) in ("helps", "hurts") and said[k] != t for k, t in truth.items()),
        "unknown": sum(said.get(k) not in ("helps", "hurts", NONE) for k in truth),
        "found": int(all(k in kept for k, t in truth.items() if t == "helps")),
        "useless_kept": sum(truth[k] != "helps" for k in kept),
        "gain": worth(name, round_, kept),
        "confirmed_on_new_seeds": len(fresh) >= 3,
        "said": said,
        "next": kept,
        "seeds_each": {k: seeds_of(log, v) for k, v in r.items()},
        "runs": len(log),
        "why": answer.get("why"),
    }


def true(name: str, got: dict) -> tuple[str, bool]:
    from truth import gain

    ok, text = True, []
    for change, says in [("new", None), *((k, t) for k, (_, t) in TASKS[name][2].items())]:
        by, varies = gain(got, change)
        text.append(f"{change} {by:+.3f} ({varies:.3f})")
        luck = varies / len(got["old"]) ** 0.5
        ok &= {None: True, "helps": by > 2 * luck, "hurts": by < 0, NONE: abs(by) < max(0.015, 2 * luck)}[
            says
        ]
    return ", ".join(text), ok
