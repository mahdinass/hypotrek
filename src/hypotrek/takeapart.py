"""Take a finished model apart: which of its changes made it better?

The search is over and the model is good. Between the first version and the final one lie many changes, and nobody knows which
of them it needs. This module undoes them, alone and together, over several seeds, and says for each whether the final model
gets worse without it.

Undoing one change at a time, with the same number of seeds for all, wastes runs and misses something:

- Most changes turn out to do nothing. Undoing all of those **together** says so for every one of them at once, and it is the
  only way to see that two changes cover for each other: the model does well without either, and breaks without both.
- The runs belong where the answer is still open, not where it is clear.

So after one run without each change, the next run is always the one that settles most of what is still open.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hypotrek.errors import HypoTrekError

SURE = 0.9  # how probable a statement must be before it is made
SHARE = (
    0.1  # a change matters if the final model loses more than this share of the whole improvement without it
)
SIZES = (0.1, 0.25, 0.5)  # what a change may be worth, as a share of the whole improvement
TOGETHER = (0.02, 0.08, 0.2)  # what two changes may be worth more, or less, together than apart
LUCK = (0.01, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0)  # what another seed does
LEVEL = 3.0  # nothing is assumed about the score itself


@dataclass(frozen=True)
class Run:
    undone: frozenset[str]
    seed: int
    error: float  # lower is better


@dataclass
class Belief:
    """What the runs say about the loss without any set of changes, as shares of the whole improvement."""

    changes: list[str]
    runs: list[Run]
    parts: tuple[float, ...] = field(default=())

    def __post_init__(self) -> None:
        import numpy as np

        full = [r.error for r in self.runs if not r.undone]
        first = [r.error for r in self.runs if len(r.undone) == len(self.changes)]
        self.base = sum(full) / len(full)
        self.whole = sum(first) / len(first) - self.base
        if self.whole <= 0:
            raise ValueError(
                "The final version is not better than the first one, so there is nothing to take apart."
            )
        self.x = self._matrix([r.undone for r in self.runs])
        self.seeds = np.array([r.seed for r in self.runs])
        self.y = np.array([(r.error - self.base) / self.whole for r in self.runs])
        self.parts = self.parts or max(itertools.product(SIZES, TOGETHER, LUCK), key=self._fit)
        self._fit(self.parts)

    def _matrix(self, sets: list[frozenset[str]]) -> Any:
        import numpy as np

        return np.array([[float(c in s) for c in self.changes] for s in sets]).reshape(
            len(sets), len(self.changes)
        )

    def _kernel(self, a: Any, b: Any) -> Any:
        size, together, _ = self.parts_now
        inner = a @ b.T
        return size**2 * inner + together**2 * (inner**2 - inner) / 2 + LEVEL**2

    def _noise(self, seeds: Any) -> Any:
        """Runs with the same seed share a part of their luck."""
        import numpy as np

        luck = self.parts_now[2]
        return luck**2 * (0.5 * np.eye(len(seeds)) + 0.5 * (seeds[:, None] == seeds[None, :]))

    def _fit(self, parts: tuple[float, ...]) -> float:
        import numpy as np

        self.parts_now = parts
        half = np.linalg.cholesky(self._kernel(self.x, self.x) + self._noise(self.seeds))
        z = np.linalg.solve(half, self.y)
        self.half, self.weights = half, np.linalg.solve(half.T, z)
        return float(-z @ z / 2 - np.log(np.diag(half)).sum())

    def loss(self, sets: list[frozenset[str]]) -> tuple[Any, Any]:
        """For every set of changes: the loss without them, and its standard error."""
        import numpy as np

        new = self._matrix([*sets, frozenset()])
        k = self._kernel(new, self.x)
        v = np.linalg.solve(self.half, k.T)
        cov = self._kernel(new, new) - v.T @ v
        mean = k @ self.weights
        var = np.diag(cov)[:-1] + cov[-1, -1] - 2 * cov[:-1, -1]
        return mean[:-1] - mean[-1], np.sqrt(np.maximum(var, 1e-12))

    def matters(self, sets: list[frozenset[str]]) -> list[float]:
        """The probability that the model is clearly worse without each set."""
        mean, se = self.loss(sets)
        return [0.5 * math.erfc((SHARE - m) / s / math.sqrt(2)) for m, s in zip(mean, se)]


def improved(changes: list[str], runs: list[Run]) -> bool:
    """Whether the final version is better than the first one in these runs. If not, there is nothing to share out."""
    full = [r.error for r in runs if not r.undone]
    first = [r.error for r in runs if len(r.undone) == len(changes)]
    return sum(first) / len(first) > sum(full) / len(full)


def droppable(b: Belief, sure: float) -> frozenset[str]:
    """The longest set that can go, built from the change that is missed least."""
    alone, _ = b.loss([frozenset([c]) for c in b.changes])
    out: frozenset[str] = frozenset()
    for _, c in sorted(zip(alone, b.changes)):
        more = out | {c}
        if len(more) < len(b.changes) and 1 - b.matters([more])[0] >= sure:
            out = more
    return out


def next_runs(
    changes: list[str], runs: list[Run], left: int, count: int = 1
) -> list[tuple[frozenset[str], int]]:
    """The runs to make now. Empty when no run is left or nothing is open."""
    nothing, everything = frozenset[str](), frozenset(changes)
    singles = [frozenset([c]) for c in changes]
    done = {(r.undone, r.seed) for r in runs}
    first = [(nothing, 0), (everything, 0), *((s, 0) for s in singles), (nothing, 1)]
    todo = [x for x in first if x not in done]
    if todo:
        return todo[: min(left, count if runs else len(todo))]
    if not improved(changes, runs):  # luck hides the improvement, so look at the two ends again
        end = min((nothing, everything), key=lambda s: sum(r.undone == s for r in runs))
        return [(end, next(i for i in itertools.count() if (end, i) not in done))][:left]
    out: list[tuple[frozenset[str], int]] = []
    belief = Belief(changes, runs)
    imagined = list(runs)
    while len(out) < min(left, count):
        likely, sure = droppable(belief, 0.5), droppable(belief, SURE)
        options = dict.fromkeys([*singles, nothing, likely, sure, *(likely - {c} for c in likely)])
        questions = [*singles, *(s for s in (likely,) if len(s) > 1)]

        def open_after(option: frozenset[str], belief: Belief = belief, questions: Any = questions) -> float:
            seed = next(i for i in itertools.count() if (option, i) not in done)
            b = belief
            if option is not None:
                b = Belief(changes, [*imagined, Run(option, seed, belief.base)], belief.parts)
            mean, _ = belief.loss(questions)
            _, se = b.loss(questions)
            return sum(_open(m, s) * (3 if len(q) > 1 else 1) for m, s, q in zip(mean, se, questions))

        best = min(options, key=open_after)
        seed = next(i for i in itertools.count() if (best, i) not in done)
        mean, _ = belief.loss([best])
        guess = belief.base + float(mean[0]) * belief.whole
        out.append((best, seed))
        done.add((best, seed))
        imagined.append(Run(best, seed, guess))
        belief = Belief(changes, imagined, belief.parts)
    return out


def _open(mean: float, se: float) -> float:
    """How far a question is from settled: 0 when one side of the line is as good as certain."""
    p = 0.5 * math.erfc((SHARE - mean) / se / math.sqrt(2))
    return min(p, 1 - p)


def conclude(changes: list[str], runs: list[Run]) -> dict[str, Any]:
    """What may be said: each change matters, does not, or is unknown, and which can go at the same time."""
    if not improved(changes, runs):
        raise ValueError(
            "The final version is not better than the first one, so there is nothing to take apart."
        )
    b = Belief(changes, runs)
    singles = [frozenset([c]) for c in changes]
    (mean, se), p = b.loss(singles), b.matters(singles)
    said = {
        c: {
            "says": "matters" if q >= SURE else "does not matter" if q <= 1 - SURE else "unknown",
            "loss": round(float(m), 3),
            "se": round(float(s), 3),
            "runs": sum(r.undone == {c} for r in runs),
        }
        for c, q, m, s in zip(changes, p, mean, se)
    }
    top = max(changes, key=lambda c: said[c]["loss"])
    if said[top]["says"] != "matters":
        top = "unknown"
    # Only a set that was really undone together, with two seeds, may be promised.
    tried = [s for s in {r.undone for r in runs} if len({r.seed for r in runs if r.undone == s}) >= 2]
    fine = [s for s, q in zip(tried, b.matters(tried)) if s and q <= 1 - SURE and len(s) < len(changes)]
    drop = max(fine, key=lambda s: (len(s), -b.loss([s])[0][0]), default=frozenset[str]())
    return {"whole": b.whole, "settings": said, "main": top, "drop": sorted(drop), "luck": b.parts[2]}


def settings_of(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise HypoTrekError(f"{path} cannot be read as JSON: {e}") from None
    if not isinstance(found, dict):
        raise HypoTrekError(f"{path} must hold settings by name.")
    return found


def undo(first: dict[str, Any], final: dict[str, Any], names: frozenset[str]) -> dict[str, Any]:
    """The final settings with these put back. One that the first version did not have is taken out."""
    out = {k: v for k, v in final.items() if k not in names or k in first}
    return out | {k: first[k] for k in names if k in first}


def report(
    answer: dict[str, Any], first: dict[str, Any], final: dict[str, Any], broken: list[str], runs: int
) -> str:
    words = {"matters": "**matters**"}
    lines = ["# What made the final version better", ""]
    lines += [
        f"From {runs} runs. The loss is the share of the whole improvement that is gone without the change.",
        "",
    ]
    lines += ["| Change | From | To | Loss without it | Verdict | Runs without only this |", "|---" * 6 + "|"]
    for k, v in sorted(answer["settings"].items(), key=lambda x: -x[1]["loss"]):
        size = f"{v['loss']:.0%} (se {v['se']:.0%})"
        cells = [
            f"`{k}`",
            json.dumps(first.get(k)),
            json.dumps(final.get(k)),
            size,
            words.get(v["says"], v["says"]),
        ]
        lines.append("| " + " | ".join([*cells, str(v["runs"])]) + " |")
    if answer["main"] == "unknown":
        lines += ["", "The runs do not show which change matters most."]
    else:
        lines += ["", f"The final version loses most without `{answer['main']}`."]
    if answer["drop"]:
        names = ", ".join(f"`{k}`" for k in answer["drop"])
        lines += ["", f"These can all go back at the same time, tested together: {names}."]
    else:
        lines += ["", "No set of changes was shown to be unneeded together."]
    calm = {k for k, v in answer["settings"].items() if v["says"] == "does not matter"}
    if calm - set(answer["drop"]):
        names = ", ".join(f"`{k}`" for k in sorted(calm - set(answer["drop"])))
        lines += [
            "",
            f"Not missed alone, but do not drop them together with those above without a test: {names}.",
        ]
    if broken:
        lines += [
            "",
            f"The final version cannot be trained without: {', '.join(f'`{k}`' for k in broken)}. Not judged.",
        ]
    lines += [
        "",
        "This holds for the data that the score was measured on. *Unknown* means that the runs do not show it.",
    ]
    return "\n".join(lines) + "\n"


def take_apart(
    first: dict[str, Any],
    final: dict[str, Any],
    train: Callable[[dict[str, Any], int, str], float | None],
    budget: int,
    log: Path,
    sign: int = -1,
) -> tuple[dict[str, Any], list[str], int]:
    """Make the runs and draw the conclusions. Every run is in ``log`` at once, so a stopped session goes on from there."""
    changes = [k for k in {**first, **final} if k not in first or k not in final or first[k] != final[k]]
    if len(changes) < 2:
        raise HypoTrekError("There are fewer than two changes, so there is nothing to take apart.")
    rows: list[dict[str, Any]] = []
    if log.exists():
        rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    log.parent.mkdir(parents=True, exist_ok=True)

    def runs_with(changes: list[str], broken: list[str]) -> list[Run]:
        """A change that cannot be undone stays in, so the version with everything undone is compared as it is."""
        out = []
        for r in rows:
            undone = frozenset(r["undone"]) - (
                set(broken) if len(r["undone"]) == len(changes) + len(broken) else set()
            )
            if r["score"] is not None and undone <= set(changes):
                out.append(Run(undone, r["seed"], -sign * r["score"]))
        return out

    broken = [r["undone"][0] for r in rows if len(r["undone"]) == 1 and r["score"] is None]
    while len(rows) < budget:
        able = [c for c in changes if c not in broken]
        failed = {(frozenset(r["undone"]), r["seed"]) for r in rows if r["score"] is None}
        todo = [x for x in next_runs(able, runs_with(able, broken), budget - len(rows)) if x not in failed]
        if not todo:
            break
        undone, seed = todo[0]
        names = set(undone) | (set(broken) if undone == frozenset(able) else set())
        name = (
            "final"
            if not names
            else "first"
            if names == set(changes)
            else "without " + ", ".join(sorted(names))
        )
        score = train(undo(first, final, frozenset(names)), seed, name)
        rows.append({"undone": sorted(names), "seed": seed, "score": score})
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rows[-1]) + "\n")
        print(f"run {len(rows)} of {budget}: {name}, seed {seed}: {score}", flush=True)
        if score is None:
            if len(undone) != 1:
                raise HypoTrekError(f"The version '{name}' cannot be trained. Try its command by hand first.")
            broken += undone
    able = [c for c in changes if c not in broken]
    return conclude(able, runs_with(able, broken)), broken, len(rows)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import re
    import shlex
    import shutil
    import subprocess
    import sys

    p = argparse.ArgumentParser(
        prog="python -m hypotrek.takeapart", description=(__doc__ or "").split("\n")[0]
    )
    p.add_argument("first", type=Path, help="The settings of the first version, a JSON file")
    p.add_argument("final", type=Path, help="The settings of the final version")
    p.add_argument("--run", required=True, help='Such as "python train.py --recipe {settings} --seed {seed}"')
    p.add_argument("--score", required=True, help="Its name in what the run prints, such as val_error")
    p.add_argument("--better", choices=("higher", "lower"), required=True)
    p.add_argument(
        "--runs",
        type=int,
        default=40,
        help="How many training runs it may use, those already in --out included",
    )
    p.add_argument(
        "--keep", action="append", default=[], help="A file that each run writes, such as predictions.csv"
    )
    p.add_argument("--out", type=Path, default=Path("takeapart"))
    a = p.parse_args(argv)
    pattern = re.compile(re.escape(a.score) + r"\W{1,5}?(-?\d[\d.]*(?:[eE][-+]?\d+)?)")

    def train(settings: dict[str, Any], seed: int, name: str) -> float | None:
        made = a.out / "settings" / f"{re.sub(r'[^A-Za-z0-9]+', '-', name)[:80]}.json"
        made.parent.mkdir(parents=True, exist_ok=True)
        made.write_text(json.dumps(settings, indent=2), encoding="utf-8")
        words = [w.format(settings=made.as_posix(), seed=seed) for w in shlex.split(a.run)]
        if words[0] in ("python", "python3"):
            words[0] = sys.executable
        done = subprocess.run(words, capture_output=True, text=True, errors="replace")
        for file in map(Path, a.keep):
            if file.exists():
                kept = a.out / "kept" / f"{made.stem}-{seed}{file.suffix}"
                kept.parent.mkdir(exist_ok=True)
                shutil.move(file, kept)
        found = pattern.findall(done.stdout)
        if done.returncode or not found:
            print((done.stderr or done.stdout)[-500:], file=sys.stderr)
            return None
        return float(found[-1]) if math.isfinite(float(found[-1])) else None

    try:
        first, final = settings_of(a.first), settings_of(a.final)
        sign = 1 if a.better == "higher" else -1
        answer, broken, used = take_apart(first, final, train, a.runs, a.out / "runs.jsonl", sign)
    except (HypoTrekError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    text = report(answer, first, final, broken, used)
    (a.out / "report.md").write_text(text, encoding="utf-8")
    (a.out / "answer.json").write_text(
        json.dumps(answer | {"cannot be undone": broken}, indent=2), encoding="utf-8"
    )
    print("\n" + text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
