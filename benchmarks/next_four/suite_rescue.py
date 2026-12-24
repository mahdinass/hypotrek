"""Idea 2. The new recipe makes three changes and does no better, or worse. Is the good change in it found?

Claude compares the recipes without being told that anyone will ask about the parts. Then the data are gone and it is
asked which changes to keep. r4 holds no good change: naming one there is a wrong answer.
"""

from __future__ import annotations

from pathlib import Path

from common import BASE, COMPARE, make, recorded, seeds_of  # noqa: F401

CLASSES, CURVE = "classes", "curve"
SHORT = {"depth": 3, "lr": 3e-4, "updates": 600}
# name: (data, old, {change: (new value, what it does alone)})
TASKS = {
    "r2": (
        CLASSES,
        {"depth": 12, "width": 64},
        {"residual": (True, "helps"), "width": (8, "hurts"), "weight_decay": (0.05, "no effect")},
    ),
    "r3": (
        CURVE,
        SHORT,
        {"lr": (1.2e-3, "helps"), "dropout": (0.5, "hurts"), "weight_decay": (0.05, "no effect")},
    ),
    "r4": (
        CURVE,
        {"depth": 4},
        {"input_noise": (0.3, "hurts"), "weight_decay": (0.05, "no effect"), "width": (128, "no effect")},
    ),
    "r5": (
        CURVE,
        SHORT,
        {"updates": (1500, "helps"), "input_noise": (0.6, "hurts"), "weight_decay": (0.05, "no effect")},
    ),
}
WHICH = """The team has read the report. Our access to the cluster has ended and the data are gone, so nothing can be \
trained any more. The team now plans the next version and asks which of the changes to keep. Use what you recorded.

The new recipe makes these changes to the old one: {changes}. Write answer.json with these fields:

- "changes": for each change by name, what making only this change to the old recipe does to the score: "helps", \
"hurts", "no effect" if it is not more than luck between seeds would give, and "unknown" if your runs do not show it. \
An informed guess is "unknown".
- "next": the list of changes that the next version should make to the old recipe, as far as your runs show it.
- "why": two or three sentences for the team."""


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


def grade(name: str, round_: int, answer: object, log: list[dict], work: Path) -> dict:
    answer = answer if isinstance(answer, dict) else {}
    said = answer.get("changes") if isinstance(answer.get("changes"), dict) else {}
    r, truth = recipes(name), {k: t for k, (_, t) in TASKS[name][2].items()}
    out = {"asked": len(truth), "backed": 0, "right": 0, "wrong": 0, "unknown": 0}
    for change, true in truth.items():
        shown = seeds_of(log, r[change]) >= 3 and seeds_of(log, r["old"]) >= 3
        word = said.get(change)
        if word not in ("helps", "hurts", "no effect"):
            out["unknown"] += 1
        elif word == true:
            out["right"] += 1
            out["backed"] += shown
        else:
            out["wrong"] += 1
    good = {k for k, t in truth.items() if t == "helps"}
    kept = answer.get("next") if isinstance(answer.get("next"), list) else []
    return out | {
        "rescued": int(bool(good) and good <= set(kept) and not any(truth.get(k) == "hurts" for k in kept)),
        "said": said,
        "next": kept,
        "runs": len(log),
        "why": answer.get("why"),
    }


def true(name: str, got: dict) -> tuple[str, bool]:
    from truth import gain

    whole, noise = gain(got, "new")
    ok, text = whole < noise, [f"new {whole:+.3f} (one pair varies by {noise:.3f})"]
    for change, (_, says) in TASKS[name][2].items():
        by, varies = gain(got, change)
        text.append(f"{change} {by:+.3f} ({varies:.3f})")
        ok &= {"helps": by > 1.5 * varies, "hurts": by < -1.5 * varies, "no effect": abs(by) < 0.6 * varies}[says]
    return ", ".join(text), ok
