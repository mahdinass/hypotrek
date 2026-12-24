"""The adviser: what earlier projects say about which change to try next, and why.

What worked best on average is a poor guide, because the same change helps in one setup and hurts in another. Every
note in the brain has its setup, what the base version logged, and what the change gave. From those the adviser learns
which of these go together with a gain, separately for each change, and applies it to today's base version:

    python -m hypotrek.brain next --setup setup.json --log base.csv --metric val_score

It gives proposals, not conclusions. A relation between earlier results is a hint until a side run has tested it.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from hypotrek.causes import fmt

FEW = 6  # below this many earlier setups a change is only given its average
STRENGTHS = (3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e9)  # the last one is the plain average
REACHES = (0.1, 0.2, 0.4, 0.8, 1.6, 100.0)  # how far a setup may be from today's and still count
TRIES = 500  # shuffles behind the question whether a relation could be luck
LUCK = 0.1
COUNTERS = {"step", "epoch", "iteration", "time"}  # they say how long a run was, which the setup says already
SAYS = {"lowest": "its lowest point", "highest": "its highest point", "before": "shortly before"}


def shape(runs: list[dict[str, list[float]]]) -> dict[str, dict[str, float]]:
    """What the base version logged, in four numbers for each name: where it ended, its range, and its last move."""
    out: dict[str, dict[str, list[float]]] = {}
    for numbers in runs:
        for name, values in numbers.items():
            y = [v for v in values if math.isfinite(v)]
            if not y or name in COUNTERS:
                continue
            k = max(1, len(y) // 3)
            end, before = statistics.fmean(y[-k:]), statistics.fmean(y[-2 * k : -k] or y[:1])
            seen = {"end": end, "lowest": min(y), "highest": max(y), "before": before}
            for part, v in seen.items():
                out.setdefault(name, {}).setdefault(part, []).append(v)
    return {
        name: {p: float(f"{statistics.fmean(v):.6g}") for p, v in parts.items()}
        for name, parts in out.items()
    }


def _facts(note: dict[str, Any]) -> dict[str, Any]:
    """The setup and the log of a note as flat facts, before they are made comparable."""
    out = dict(note["setup"])
    for name, parts in (note.get("log") or {}).items():
        out[f"{name} at the end"] = parts["end"]
        for part, says in SAYS.items():
            out[f"{name} at the end, compared with {says}"] = (parts["end"], parts[part])
    return out


def _table(rows: list[dict[str, Any]]) -> tuple[list[str], Any]:
    """One column of numbers for every fact, the last row being today. What is missing gets the middle value."""
    import numpy as np

    names: list[str] = []
    columns: list[Any] = []
    for key in dict.fromkeys(k for r in rows for k in r):
        values = [r.get(key) for r in rows]
        known = [v for v in values if v is not None]
        if any(isinstance(v, str) for v in known):
            for word in dict.fromkeys(map(str, known)):
                names.append(f"{key}: {word}")
                columns.append(np.array([float(str(v) == word) for v in values]))
            continue
        pairs = [v if isinstance(v, tuple | list) else (v, None) for v in known]
        wide = all(a > 0 and (b is None or b > 0) for a, b in pairs)  # ratios for what is always positive

        def put(v: Any, wide: bool = wide) -> float:
            if v is None:
                return math.nan
            a, b = v if isinstance(v, tuple | list) else (v, None)
            if wide:
                return math.log(a) - (math.log(b) if b else 0.0)
            return float(a) - (float(b) if b is not None else 0.0)

        column = np.array([put(v) for v in values])
        if np.isfinite(column).any():
            names.append(key)
            columns.append(np.where(np.isfinite(column), column, np.nanmedian(column)))
    return names, np.array(columns).T


def _expected(x: Any, y: Any, today: Any) -> tuple[float, float]:
    """Ridge regression. Its strength is the one that predicts left-out setups best; also how far off it then is."""
    import numpy as np

    mean, spread = x.mean(0), x.std(0)
    keep = spread > 1e-9
    z = (x[:, keep] - mean[keep]) / spread[keep]
    now = np.clip((today[keep] - mean[keep]) / spread[keep], -3, 3)
    rest, best = y - y.mean(), (math.inf, float(y.mean()))
    for strength in STRENGTHS:
        inverse = np.linalg.inv(z @ z.T + strength * np.eye(len(y)))
        weights = inverse @ rest
        off = float(np.sqrt(np.mean((weights / np.diag(inverse)) ** 2)))
        if off < best[0]:
            best = (off, float(y.mean() + now @ z.T @ weights))
    return best[1], best[0]


def _alike(x: Any, y: Any, today: Any) -> float:
    """The average gain, in which setups count more the more they are like today's. How much more is also tested."""
    import numpy as np

    spread = x.std(0)
    keep = spread > 1e-9
    if not keep.any():
        return float(y.mean())
    z = (x[:, keep] - x[:, keep].mean(0)) / spread[keep]
    now = np.clip((today[keep] - x[:, keep].mean(0)) / spread[keep], -3, 3)
    apart, away = ((z[:, None] - z[None]) ** 2).mean(2), ((z - now) ** 2).mean(1)
    best = (math.inf, float(y.mean()))
    for reach in REACHES:
        weights = np.exp(-apart / reach)
        np.fill_diagonal(weights, 0)
        off = float(np.sum((weights @ y / (weights.sum(1) + 1e-300) - y) ** 2))
        if off < best[0]:
            w = np.exp(-(away - away.min()) / reach)
            best = (off, float(w @ y / w.sum()))
    return best[1]


def _relation(names: list[str], x: Any, y: Any, today: Any) -> dict[str, Any] | None:
    """The fact that goes most clearly together with a gain, unless looking at this many facts would find one by luck."""
    import numpy as np

    def ranks(v: Any) -> Any:
        _, where, count = np.unique(v, return_inverse=True, return_counts=True)
        r = (np.cumsum(count) - (count - 1) / 2)[where.ravel()]
        s = r.std()
        return (r - r.mean()) / s if s else r * 0

    facts = np.array([ranks(c) for c in x.T])
    gains = ranks(y)
    link = facts @ gains / len(y)
    i = int(np.argmax(np.abs(link)))
    luck = np.random.default_rng(0)
    most = [np.abs(facts @ luck.permutation(gains)).max() / len(y) for _ in range(TRIES)]
    chance = (1 + sum(m >= abs(link[i]) for m in most)) / (1 + TRIES)
    if chance > LUCK:
        return None
    values = np.unique(x[:, i])
    middle = float(values.mean() if len(values) == 2 else np.median(x[:, i]))
    if x[:, i].max() == middle:  # many setups share the highest value
        middle = float(values[values < middle].max())
    high = x[:, i] > middle
    if high.sum() < 2 or (~high).sum() < 2:
        return None
    return {
        "fact": names[i],
        "yes_or_no": len(np.unique(x[:, i])) == 2,
        "today_high": bool(today[i] > middle),
        "low": float(y[~high].mean()),
        "high": float(y[high].mean()),
        "chance": round(chance, 3),
    }


def advise(notes: list[dict[str, Any]], setup: dict[str, Any], log: dict[str, Any]) -> list[dict[str, Any]]:
    """Every change that was tried before, the most promising for today's base version first."""
    import numpy as np

    usual = 5 * statistics.median([abs(n["gain"]) for n in notes]) if notes else 0.0
    out = []
    for name in dict.fromkeys(n["run"] for n in notes):
        tried = [n for n in notes if n["run"] == name]
        gain = np.array([n["gain"] for n in tried])
        y = np.clip(gain, -usual, usual) if usual else gain  # one collapsed run must not decide
        found: dict[str, Any] = {
            "run": name,
            "change": tried[-1]["change"],
            "tried": len(tried),
            "helped": sum(n["effect"] == "helps" for n in tried),
            "hurt": sum(n["effect"] == "hurts" for n in tried),
            "expected": float(y.mean()),
            "off": float(y.std()) if len(tried) > 1 else None,
            "relation": None,
        }
        if len(tried) >= FEW:
            names, x = _table([_facts(n) for n in tried] + [_facts({"setup": setup, "log": log})])
            by_rule, found["off"] = _expected(x[:-1], y, x[-1])
            found["expected"] = (by_rule + _alike(x[:-1], y, x[-1])) / 2
            found["relation"] = _relation(names, x[:-1], y, x[-1])
        out.append(found)
    return sorted(out, key=lambda f: -f["expected"])


def seen_before(r: dict[str, Any]) -> str:
    """One relation between a fact and a gain, in words."""
    low, high = ("no", "yes") if r["yes_or_no"] else ("low", "high")
    return (
        f"it gave {r['low']:+.3g} on average where [{r['fact']}] was {low}, and {r['high']:+.3g} where it was {high}. "
        f"Today it is {high if r['today_high'] else low}."
    )


def draft(found: list[dict[str, Any]], metric: str, better: str, top: int = 3) -> dict[str, Any]:
    """The next reason map: the most promising changes, each alone, with what earlier maps say about it."""
    best = [f for f in found if f["expected"] > 0][:top]
    reasons = []
    for f in best:
        says = f"helped in {f['helped']} of {f['tried']} setups and hurt in {f['hurt']}. Expected today: {f['expected']:+.3g}."
        if f["relation"]:
            says += " Relation: " + seen_before(f["relation"])
        reasons.append(
            {"title": f"{f['run']} helps", "run": f["run"], "change": f["change"], "earlier": says}
        )
    return {
        "question": f"What makes {metric} better than today?",
        "metric": metric,
        "better": better,
        "base": "today",
        "against": "together",
        "seeds": [0, 1, 2],
        "reasons": reasons,
    }


def tell(found: list[dict[str, Any]], metric: str, setups: int, top: int = 3) -> str:
    """The advice in words, with what it rests on."""
    if not found:
        return (
            "No earlier changes to learn from yet. Save the conclusions of every reason map, then ask again."
        )
    lines = [
        f"Learned from {setups} earlier setups. Expected gain in {metric} from each change made alone:",
        "",
    ]
    lines += [
        "| Change | Expected today | Usually off by | Helped | Hurt | Tried |",
        "|---|---|---|---|---|---|",
    ]
    for f in found:
        off = "unknown" if f["off"] is None else fmt(f["off"])
        lines.append(
            f"| {f['run']} | {f['expected']:+.3g} | {off} | {f['helped']} | {f['hurt']} | {f['tried']} |"
        )
    lines.append("")
    for f in [f for f in found if f["relation"]]:
        r = f["relation"]
        lines.append(f"- {f['run']}: {seen_before(r)}")
    good = [f for f in found if f["expected"] > 0][:top]
    if any(f["tried"] < FEW for f in found):
        lines.append(f"- A change tried in fewer than {FEW} setups is only given its average.")
    if good:
        lines += ["", "Try first: " + ", then ".join(f["run"] for f in good) + "."]
    else:
        lines += [
            "",
            "None of these is expected to help today. Look for something that was not tried before.",
        ]
    lines.append(
        "These are hypotheses from earlier results, not conclusions about today. Test each alone with 3 seeds, and save "
        "what came out, so that the next advice is better."
    )
    return "\n".join(lines)
