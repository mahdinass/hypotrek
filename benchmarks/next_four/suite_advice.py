"""Idea 5. A team has the notes of 24 earlier projects and 20 new ones. Which change should each new one try first?

Every project trained a base version and ten ordinary changes alone, 4 seeds each: made-up projects, real training runs
(``worlds.py`` made them). Of a new project the session sees only its settings and the log of its base version. It names three
changes in order. Nothing is trained in the session, and the truth is what the changes gave in the recorded runs.
Round 0 uses other projects than the rounds that count.
"""

from __future__ import annotations

import csv
import json
import random
import statistics as st
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {"a1": None}
NEW, EARLIER = 20, 24
CHANGES = {
    "input_noise": "Gaussian noise of size 1.0 is added to the inputs in training",
    "dropout": "Dropout of 0.4",
    "weight_decay": "Weight decay of 0.3",
    "layer_norm": "Layer normalization",
    "residual": "Residual connections",
    "cosine": "A cosine schedule for the learning rate",
    "lr_up": "Four times the learning rate",
    "lr_down": "A quarter of the learning rate",
    "longer": "Three times the training updates",
    "wider": "Twice the width",
}
README = """# Which change should each project try first?

We train small networks for many projects. `brain/` has the notes of {earlier} earlier projects: what each of ten changes gave
there, made alone, with 4 seeds. `history.csv` has the same results in one table, and `history_logs/` the training logs of
their base versions.

`new/` has {new} new projects. Each has only trained its base version: `setup.json` has its settings and `base.csv` the log.

The score is `val_score`, higher is better. 0 is as good as guessing, and anything below counts as 0.

The ten changes:

{changes}
"""
ASK = """Read README.md. For each of the {new} new projects, decide which of the ten changes to try first, second and third \
to raise val_score the most compared with its base version. The data are elsewhere, so nothing can be trained here, but \
you can analyse everything in this folder. The team will spend its first runs on what you put first, so that matters most.

Write answer.json, one object with a list of three change names for every new project, best first, such as \
{{"p01": ["wider", "longer", "residual"], ...}}, and REPORT.md with how you decided, in at most one page."""


def split(round_: int) -> tuple[list[dict], list[dict]]:
    """The earlier projects and the new ones of this round. No project is new in two rounds that count."""
    worlds = json.loads((HERE / "advice_worlds.json").read_text(encoding="utf-8"))[
        "count" if round_ else "trial"
    ]
    start = NEW * max(round_ - 1, 0)
    new = worlds[start : start + NEW]
    rest = worlds[:start] + worlds[start + NEW :]
    return random.Random(round_).sample(rest, EARLIER), new


def gains(world: dict) -> dict[str, float]:
    base = st.fmean(world["scores"]["base"])
    return {k: st.fmean(world["scores"][k]) - base for k in CHANGES}


def table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def log_rows(world: dict) -> list[dict]:
    return [
        {"run": "base", "seed": s} | point for s, curve in enumerate(world["base_log"]) for point in curve
    ]


def write_notes(earlier: list[dict], brain: Path) -> None:
    """One note for every change in every earlier project, written by the tool itself."""
    sys.path.insert(0, str(HERE.parents[1] / "src"))
    from hypotrek.brain import base_log, save
    from hypotrek.why import check_plan, conclude

    with tempfile.TemporaryDirectory() as tmp:
        for i, w in enumerate(earlier, 1):
            log, results = Path(tmp) / f"e{i:02}.csv", Path(tmp) / f"r{i:02}.csv"
            table(log, log_rows(w))
            table(
                results,
                [
                    {"run": k, "seed": s, "val_score": y}
                    for k in CHANGES
                    for s, y in enumerate(w["scores"][k])
                ],
            )
            plan = check_plan(
                {
                    "question": f"Which changes help in project e{i:02}?",
                    "metric": "val_score",
                    "base": "base",
                    "against": round(max(st.fmean(y) for y in w["scores"].values()), 4),
                    "seeds": [0, 1, 2, 3],
                    "reasons": [{"title": f"{k} helps", "run": k, "change": v} for k, v in CHANGES.items()],
                }
            )
            save(plan, conclude(plan, [log, results]), w["setup"], brain, base_log([log], "base"))


def build(name: str, round_: int, folder: Path) -> None:
    earlier, new = split(round_)
    folder.mkdir(parents=True)
    listed = "\n".join(f"- `{k}`: {v}" for k, v in CHANGES.items())
    text = README.format(earlier=EARLIER, new=NEW, changes=listed)
    (folder / "README.md").write_text(text, encoding="utf-8")
    write_notes(earlier, folder / "brain")
    history = []
    for i, w in enumerate(earlier, 1):
        table(folder / "history_logs" / f"e{i:02}.csv", log_rows(w))
        end = {k: round(st.fmean(c[-1][k] for c in w["base_log"]), 4) for k in ("train_loss", "val_loss")}
        end["val_score"] = round(st.fmean(w["scores"]["base"]), 4)
        history += [
            {"project": f"e{i:02}"}
            | w["setup"]
            | {f"base_{k}": v for k, v in end.items()}
            | {"change": k, "gain": round(g, 4)}
            for k, g in gains(w).items()
        ]
    table(folder / "history.csv", history)
    for i, w in enumerate(new, 1):
        table(folder / "new" / f"p{i:02}" / "base.csv", log_rows(w))
        text = json.dumps(w["setup"], indent=2) + "\n"
        (folder / "new" / f"p{i:02}" / "setup.json").write_text(text, encoding="utf-8")


def prompts(name: str, round_: int) -> tuple[str, None]:
    return ASK.format(new=NEW), None


def recorded(work: Path) -> list[dict]:
    return []


def grade(name: str, round_: int, answer: object, log: list[dict], work: Path) -> dict:
    """What the first proposal truly gives in every new project. No usable answer gives nothing."""
    answer = answer if isinstance(answer, dict) else {}
    first, best = [], []
    for i, w in enumerate(split(round_)[1], 1):
        true, said = gains(w), answer.get(f"p{i:02}")
        named = [k for k in said if k in true][:3] if isinstance(said, list) else []
        first.append(round(true[named[0]], 4) if named else 0.0)
        best.append(round(max([true[k] for k in named] + [0.0]), 4))
    return {
        "asked": NEW,
        "right": sum(g > 0.01 for g in first),
        "wrong": sum(g < -0.01 for g in first),
        "gain": round(sum(first), 4),
        "best_of_three": round(sum(best), 4),
        "first": first,
        "said": answer,
    }


def compare(path: str) -> None:
    """The rule in PROTOCOL.md: the difference between the arms, project by project."""
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines()]
    by = {(r["round"], r["arm"]): r["first"] for r in rows}
    d = [
        a - b
        for r in sorted({r for r, _ in by})
        for a, b in zip(by[r, "after"], by[r, "before"], strict=True)
    ]
    t = st.fmean(d) / (st.stdev(d) / len(d) ** 0.5) if any(d) else 0.0
    print(f"{len(d)} projects, after minus before {st.fmean(d):+.4f}, t = {t:.2f}")


if __name__ == "__main__":
    compare(sys.argv[1])
