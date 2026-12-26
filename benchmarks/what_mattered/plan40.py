"""Would 40 runs have found the pairs that matter? Tries plans on the runs that rerun.py saved, without new trainings.

usage: plan40.py RERUN_DIR OUT_DIR   (OUT_DIR is the folder that behaviour.py and patterns.py wrote)
"""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from behaviour import Case
from patterns import clear, p_of_t

BUDGET, LINE, TRIES = 40, 0.10, 60
PLANS = ("random", "largest alone", "smallest alone", "overlap", "learning", "shift product", "shift sum")
ACTIVE = 8.0  # cycles that a change must move the predictions to count as active


class Saved:
    """The errors of one model by seed: ``one[change, seed]`` and ``two[pair, seed]``, as shares of the improvement."""

    def __init__(self, c: Case, marked: pd.DataFrame) -> None:
        self.lab, self.changes = c.lab, sorted(c.settings)
        self.pairs = list(itertools.combinations(range(len(self.changes)), 2))
        other = c.other is not None

        def errors(name: str) -> np.ndarray:
            return c.overall(name, "val", 5, other)

        final, start = errors("final"), errors("start")
        whole = start.mean() - final.mean()
        self.final = (final - final.mean()) / whole
        # Two more runs of the final model for the plan, with seeds that the truth does not use.
        self.more = (c.off("final", "val")[5:].mean(1) - final.mean()) / whole
        self.one = np.stack([(errors(k) - final.mean()) / whole for k in self.changes])
        self.two = np.stack(
            [
                (errors("+".join((self.changes[a], self.changes[b]))) - final.mean()) / whole
                for a, b in self.pairs
            ]
        )
        a, b = map(np.array, zip(*self.pairs))
        self.a, self.b = a, b
        self.effect = self.two - self.one[a] - self.one[b] + self.final
        m = marked[marked["model"] == c.lab].set_index(["a", "b"])["clear_val"]
        self.clear = np.array([m[self.changes[x], self.changes[y]] for x, y in self.pairs])
        w = c.parts["val"][1].T
        self.at = np.stack(
            [c.p[k][:5] @ w for k in self.changes]
        )  # change, seed, battery: the mean prediction
        self.at_final = c.p["final"] @ w
        base = (c.p["final"][5:] @ w).mean(0)
        shift = np.stack([(c.p[k][:5] @ w) - base for k in self.changes])  # change, seed, battery
        size = np.sqrt((shift**2).sum(2))
        self.overlap = (shift[a] * shift[b]).sum(2) / (size[a] * size[b])


def order(
    m: Saved,
    plan: str,
    seen: np.ndarray,
    one: np.ndarray,
    moved: np.ndarray,
    seed: int,
    r: np.random.Generator,
) -> np.ndarray:
    """In which order the plan runs the pairs. ``seen`` is what each pair's run would show, read only once it is run."""
    n, luck = len(m.pairs), r.random(len(m.pairs)) * 1e-9
    if plan == "random":
        return r.permutation(n)
    if plan in ("largest alone", "smallest alone"):
        s = np.abs(one[m.a]) * np.abs(one[m.b]) + luck
        return np.argsort(-s if plan == "largest alone" else s)
    if plan in ("shift product", "shift sum"):
        a, b = moved[m.a], moved[m.b]
        return np.argsort(-(a * b if plan == "shift product" else a + b) + luck)
    if plan == "overlap":
        return np.argsort(-np.abs(m.overlap[:, seed]) + luck)
    k = len(m.changes)
    done, total, count = [], np.zeros(k), np.zeros(k)
    free = np.ones(n, bool)
    while free.any():
        new = (count == 0).astype(float)
        if new.any():
            score = new[m.a] + new[m.b]
        else:
            usual = total.sum() / count.sum()
            each = (total + usual) / (count + 1)
            score = each[m.a] + each[m.b]
        i = int(np.argmax(np.where(free, score + luck * r.permutation(n), -np.inf)))
        free[i] = False
        done.append(i)
        for c in (m.a[i], m.b[i]):
            total[c] += abs(seen[i])
            count[c] += 1
    return np.array(done)


def tries(m: Saved, plan: str, line: float = LINE) -> pd.DataFrame:
    rows, n = [], len(m.pairs)
    left = BUDGET - 4 - len(m.changes)
    for seed in range(5):
        rest = [s for s in range(5) if s != seed]
        important = m.clear & (np.abs(m.effect[:, rest].mean(1)) >= line)
        hidden = important & (m.one[m.a][:, rest].mean(1) < LINE) & (m.one[m.b][:, rest].mean(1) < LINE)
        hidden &= m.two[:, rest].mean(1) > LINE
        for t in range(TRIES):
            r = np.random.default_rng([seed, t])
            two = r.choice(5, 2, replace=False)
            final = (m.final[seed] + m.more[two].sum()) / 3
            moved = np.abs(m.at[:, seed] - m.at_final[[seed, *(two + 5)]].mean(0)).mean(1)
            active = moved >= ACTIVE
            kept = active[m.a] & active[m.b]
            one = m.one[:, seed] - final
            seen = m.two[:, seed] - final - one[m.a] - one[m.b]
            o = order(m, plan, seen, one, moved, seed, r)
            hit = np.cumsum((important & (np.abs(seen) >= line))[o])
            said = (np.abs(seen) >= line)[o[:left]]
            enough = np.nonzero(hit >= 0.75 * important.sum())[0]
            rows.append(
                {
                    "model": m.lab,
                    "plan": plan,
                    "important": important.sum(),
                    "ran": important[o[:left]].sum() / important.sum(),
                    "found": hit[left - 1] / important.sum(),
                    "right": important[o[:left]][said].mean() if said.any() else math.nan,
                    "reported": said.sum(),
                    "backups": hidden.sum(),
                    "backups_found": (hidden & (np.abs(seen) >= line))[o[:left]].sum(),
                    "runs_for_75": BUDGET - left + enough[0] + 1 if len(enough) else BUDGET - left + n + 1,
                    "pairs_kept": kept.mean(),
                    "important_kept": (kept & important).sum() / important.sum(),
                    "all_pairs_found": hit[-1] / important.sum(),
                }
            )
    return pd.DataFrame(rows)


def luck(models: list[Saved], times: int = 4000) -> None:
    """How many pairs would be called clear if no two changes had any effect on each other?

    Each pair's effect is centred at zero, and the seeds of a model change sign together, as its pairs share the runs of the
    final model and of the single changes.
    """
    r, k = np.random.default_rng(0), 5
    real = [m.effect for m in models]
    size, t = (
        np.concatenate([e.mean(1) for e in real]),
        np.concatenate([e.mean(1) / (e.std(1, ddof=1) / math.sqrt(k)) for e in real]),
    )
    p = p_of_t(t, k - 1)
    print(
        f"seen: {(p < 0.05).sum()} pairs with p < 0.05, {(clear(p) & (np.abs(size) > 0.05)).sum()} clear and over 5%, "
        f"{(clear(p) & (np.abs(size) >= LINE)).sum()} clear and over 10%"
    )
    raw, called, big, wide = [], [], [], []
    for _ in range(times):
        fake = []
        for e in real:
            x = (e - e.mean(1, keepdims=True)) * math.sqrt(k / (k - 1))
            fake.append(x[:, r.integers(0, k, k)] * r.choice([-1, 1], k))
        x = np.concatenate(fake)
        se = np.maximum(x.std(1, ddof=1) / math.sqrt(k), 1e-9)
        q = p_of_t(x.mean(1) / se, k - 1)
        ok = clear(q)
        raw.append((q < 0.05).sum())
        called.append((ok & (np.abs(x.mean(1)) > 0.05)).sum())
        big.append((ok & (np.abs(x.mean(1)) >= LINE)).sum())
        wide.append((np.abs(x.mean(1)) >= LINE).sum())
    for name, v in (
        ("p < 0.05", raw),
        ("clear and over 5%", called),
        ("clear and over 10%", big),
        ("over 10%, clear or not", wide),
    ):
        print(
            f"luck alone: {name}: {np.mean(v):.2f} on average, {np.percentile(v, 95):.0f} in the worst 5%, max {max(v)}"
        )


def main() -> None:
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    marked = pd.read_csv(out / "pairs_marked.csv")
    models = [Saved(Case(f), marked) for f in sorted(source.iterdir()) if (f / "names.json").exists()]
    luck(models)
    for line in (LINE, 0.2):
        show(models, line, out)


def show(models: list[Saved], line: float, out: Path) -> None:
    print(f"\n## Important means at least {line:.0%}")
    t = pd.concat([tries(m, plan, line) for m in models for plan in PLANS])
    g = t.groupby(["plan", "model"], sort=False).mean().round(3)
    print(g.to_string())
    print("\nmean over the three models")
    print(
        g.groupby("plan", sort=False)[["ran", "found", "right", "backups_found", "backups", "runs_for_75"]]
        .mean()
        .round(3)
        .to_string()
    )
    g.to_csv(out / f"plan40_{line:.0%}.csv".replace("%", ""))


if __name__ == "__main__":
    main()
