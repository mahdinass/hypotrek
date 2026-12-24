"""Why did we get this result? A map made before the runs, and a conclusion after them.

A result (one version scores better than another, or a model misses its target) has several possible
reasons. Logging alone shows which signals changed along with the result, which is a hint and not a
reason. A reason can be concluded when its own change was also run by itself, beside the others. So the
plan names, for every reason, the side run that would settle it, and a number to log that shows how it works:

    {
      "question": "Why do the wide and the narrow network differ?",
      "metric": "val_error", "better": "lower", "use": "last",
      "base": "wide", "against": "narrow", "seeds": [0, 1, 2, 3],
      "reasons": [
        {"title": "The wide network takes too large steps",
         "run": "wide_small_steps", "change": "The wide network with a lower learning rate",
         "log": "step_size", "expect": "lower"}
      ]
    }

``base`` is the version that every side run starts from. ``against`` is the other version, or a number: the
score that was hoped for. Which of them does better need not be known. ``log`` and ``expect`` may be left out;
then the plan can show which change matters, but not how. ``"setup"`` may say what was run, for the reader.

A reason can also say *how* one change works. ``of`` names the version whose gain it explains, and its side run is one
of two kinds: the base version with only that effect, or, with ``"hold": true``, the changed version with that
effect taken away. ``log`` then checks the side run itself: it must bring the number to where it belongs. ``expect``
may be left out here, and a wrong guess in it does not stop the conclusion.

    {"title": "Cosine only helps because its steps are smaller on average", "of": "cosine",
     "run": "small_steps", "change": "Constant steps of the same average size", "log": "mean_lr", "expect": "lower"}

    python -m hypotrek.why why.json                # before: what could be concluded, and what to run
    python -m hypotrek.why why.json results.csv    # after: the conclusion for every reason

The results are a .csv or .jsonl table with the columns run, seed, the metric and the logged numbers (one row
per run, or one per evaluation), or folders recorded with ``Recorder(..., config={"run": "wide", "seed": 0})``.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

from hypotrek.causes import fmt, number
from hypotrek.errors import HypoTrekError

SUPPORTED = "supported"
UNCLEAR = "carries the difference, not shown how"
CARRIES = "carries the difference"  # and another reason in the map says how
RULED_OUT = "ruled out as the main reason"
NOT_SETTLED = "not settled"
HINT = "only a hint"
HELPS, HURTS = "helps", "hurts"  # what a change does alone, whatever the whole new version does
HOW, NOT_HOW = "this is mainly how it works", "not mainly how it works"

MOST, LITTLE = 2 / 3, 1 / 3  # share of the difference that a side run must, or must not, bring back
# 5% points of Student's t by degrees of freedom; between entries the stricter one is used. Two-sided for the
# difference itself, whose direction is not known beforehand, one-sided for what follows from a reason.
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}
T95 |= {15: 1.753, 20: 1.725, 30: 1.697}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
T975 |= {15: 2.131, 20: 2.086, 30: 2.042}

TITLE = "A possible reason for the result, in one sentence"
SIDE_RUN = {
    "run": "Name of the side run that makes only this change to the base version",
    "change": "What that side run changes, in one sentence",
}
SIGNAL = {
    "log": "A number that should change if this is the reason",
    "expect": "higher or lower: how that number should differ from the base version",
}


def check_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Refuse a plan that could not lead to a conclusion, before any time is spent on it."""

    def need(ok: Any, message: str) -> None:
        if not ok:
            raise HypoTrekError(message)

    def text(x: Any) -> bool:
        return isinstance(x, str) and bool(x.strip())

    need(isinstance(plan, dict), "A plan is a JSON object. See the top of hypotrek/why.py for an example.")
    plan = {{"worse": "base", "best": "against"}.get(k, k): v for k, v in plan.items()}  # earlier names
    for key in ("question", "metric", "base"):
        need(text(plan.get(key)), f"The plan needs {key!r}, a text.")
    other = plan.get("against")
    is_number = isinstance(other, int | float) and not isinstance(other, bool) and math.isfinite(other)
    need(text(other) or is_number, "'against' is the other version, or the score that was hoped for.")
    need(other != plan["base"], "'base' and 'against' must be different versions.")
    out = {"better": "higher", "use": "last", **plan}
    need(out["better"] in ("higher", "lower"), "'better' must be higher or lower.")
    need(out["use"] in ("last", "mean", "best"), "'use' must be last, mean or best.")
    seeds = out.get("seeds")
    need(
        isinstance(seeds, list) and len(seeds) >= 3 and len(set(seeds)) == len(seeds),
        "'seeds' needs at least 3 different seeds: with fewer, luck cannot be told from a reason.",
    )
    reasons = out.get("reasons")
    need(isinstance(reasons, list) and reasons, "The plan needs 'reasons', at least one.")
    taken = {plan["base"], other}
    for i, r in enumerate(reasons, 1):  # type: ignore[arg-type]
        need(isinstance(r, dict) and text(r.get("title")), f"Reason {i} needs 'title': {TITLE}.")
        need(
            "run" in r or "log" in r,
            f"Reason {i} needs a side run ({SIDE_RUN}) or a number to log ({SIGNAL}).",
        )
        if "log" in r:
            need(text(r["log"]), f"Reason {i}: 'log' is the name of a number.")
            need(
                r.get("expect") in ("higher", "lower") or ("of" in r and "expect" not in r),
                f"Reason {i}: 'expect' must be higher or lower.",
            )
        if "run" in r:
            need(all(text(r.get(k)) for k in SIDE_RUN), f"Reason {i}: a side run has: {SIDE_RUN}.")
            need(r["run"] not in taken, f"Reason {i}: the side run {r['run']!r} is already used.")
            need(text(r.get("earlier", "-")), f"Reason {i}: 'earlier' is a text, what earlier maps say.")
            taken.add(r["run"])
    ran = {r["run"] for r in reasons if "run" in r and "of" not in r}  # type: ignore[union-attr]
    for i, r in enumerate(reasons, 1):  # type: ignore[arg-type]
        if "of" in r:
            known = sorted(ran | ({other} if text(other) else set()))
            need(r["of"] in known, f"Reason {i}: 'of' names the version it explains: {', '.join(known)}.")
            need("run" in r and "log" in r, f"Reason {i} says how {r['of']} works: it needs 'run' and 'log'.")
        need(
            "of" in r or "hold" not in r, f"Reason {i}: 'hold' needs 'of', the version that is changed back."
        )
        need(isinstance(r.get("hold", False), bool), f"Reason {i}: 'hold' is true or false.")
    return out


def runs_needed(plan: dict[str, Any]) -> list[str]:
    names = [plan["base"], *([plan["against"]] if isinstance(plan["against"], str) else [])]
    return names + [r["run"] for r in plan["reasons"] if r.get("run")]


# ------------------------------------------------------------------------------------------------ after
def _clear(diffs: list[float], table: dict[int, float] = T95) -> bool:
    """Is the mean of these paired differences above zero by more than luck would give?"""
    if len(diffs) < 3:
        return False
    mean, sd = statistics.fmean(diffs), statistics.stdev(diffs)
    if sd == 0:
        return mean > 0
    limit = table[max(k for k in table if k <= len(diffs) - 1)]
    return mean / (sd / math.sqrt(len(diffs))) > limit


Run = tuple[str, Any, Any, dict[str, list[float]]]  # where from, version, seed, every number over time


def _table(path: Path) -> list[Run]:
    try:
        text = path.read_text(encoding="utf-8-sig")
        if path.suffix.lower() == ".csv":
            rows: list[dict[str, Any]] = list(csv.DictReader(text.splitlines()))
        else:
            rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    except (OSError, ValueError) as e:
        raise HypoTrekError(f"Cannot read the results {path}: {e}") from e
    runs: dict[tuple[Any, Any], dict[str, list[float]]] = {}
    for row in rows:
        if not isinstance(row, dict) or "run" not in row or "seed" not in row:
            raise HypoTrekError(f"{path.name} needs the columns run and seed in every row.")
        seed = row["seed"]
        if isinstance(seed, str) and seed.strip().lstrip("-").isdigit():
            seed = int(seed)
        numbers = runs.setdefault((row["run"], seed), {})
        for k, x in row.items():
            if k in ("run", "seed") or x is None or x == "" or isinstance(x, dict | list | bool):
                continue
            with contextlib.suppress(ValueError):
                numbers.setdefault(k, []).append(float(x))
    return [(f"{name}, seed {seed}", name, seed, y) for (name, seed), y in runs.items()]


def _read(paths: list[str | Path]) -> list[Run]:
    from hypotrek.explain import load

    out: list[Run] = []
    folders = [Path(p) for p in paths]
    for path in folders:  # a folder with recorded runs in it stands for all of them
        inside = [] if path.suffix or (path / "run.json").exists() else sorted(path.glob("*/run.json"))
        folders += [p.parent for p in inside]
        if inside:
            continue
        if path.suffix.lower() in (".csv", ".jsonl"):
            out += _table(path)
        else:
            v = load(path)
            config = v.run.get("config") or {}
            numbers = {k: [y for _, y in points] for k, points in v.metrics.items()}
            out.append((path.name, config.get("run"), config.get("seed"), numbers))
    return out


def conclude(plan: dict[str, Any], runs: list[str | Path]) -> dict[str, Any]:
    """Judge every reason in the plan. ``runs`` are result tables, or folders written by the recorder."""
    plan = check_plan(plan)
    pick = {
        "last": lambda y: y[-1],
        "mean": statistics.fmean,
        "best": max if plan["better"] == "higher" else min,
    }[plan["use"]]
    logs = [r["log"] for r in plan["reasons"] if "log" in r]
    score: dict[str, dict[Any, float]] = {}
    signal: dict[str, dict[Any, dict[str, float]]] = {}
    problems = []
    for source, name, seed, numbers in _read(runs):
        if name not in runs_needed(plan) or seed not in plan["seeds"]:
            problems.append(f"{source} is not in the plan and was left out")
            continue
        if seed in score.get(name, {}):
            raise HypoTrekError(f"Two recorded runs for {name}, seed {seed}. Say which one counts.")
        y = numbers.get(plan["metric"])
        if not y or not math.isfinite(pick(y)):
            problems.append(f"{source} has no usable {plan['metric']}")
            continue
        score.setdefault(name, {})[seed] = pick(y)
        signal.setdefault(name, {})[seed] = {k: statistics.fmean(numbers[k]) for k in logs if numbers.get(k)}
    for name in runs_needed(plan):
        gone = [s for s in plan["seeds"] if s not in score.get(name, {})]
        if gone:
            problems.append(f"no result for {name}, seed {', '.join(map(str, gone))}")

    base, against = score.get(plan["base"], {}), plan["against"]
    top = score.get(against, {}) if isinstance(against, str) else dict.fromkeys(base, float(against))
    gap = [top[s] - base[s] for s in plan["seeds"] if s in top and s in base]
    sign = 1 if not gap or statistics.fmean(gap) >= 0 else -1  # which one is higher is found, not assumed

    def apart(a: dict[Any, float], b: dict[Any, float]) -> list[float]:
        return [sign * (a[s] - b[s]) for s in plan["seeds"] if s in a and s in b]

    real = _clear(apart(top, base), T975)
    out: dict[str, Any] = {
        "question": plan["question"],
        "setup": plan.get("setup", ""),
        "difference_is_real": real,
        "new_is_better": real and (sign > 0) == (plan["better"] == "higher"),
        "difference": _difference(plan, sign, statistics.fmean(gap)) if real else "",
        "scores": {
            n: {str(s): number(x) for s, x in v.items()} for n in runs_needed(plan) if (v := score.get(n))
        },
        "problems": problems,
        "reasons": [],
    }
    for r in plan["reasons"]:
        if "of" in r:
            versions = {
                k: score.get(n, {}) for k, n in (("base", plan["base"]), ("of", r["of"]), ("run", r["run"]))
            }
            numbers = {
                k: {s: x[r["log"]] for s, x in signal.get(n, {}).items() if r["log"] in x}
                for k, n in (("base", plan["base"]), ("of", r["of"]), ("run", r["run"]))
            }
            out["reasons"].append({**r, **_how(r, plan["seeds"], versions, numbers)})
            continue
        out["reasons"].append({**r, **_judge(r, real)})  # filled in below
        found = out["reasons"][-1]
        arm = r.get("run")
        other = arm or (against if isinstance(against, str) else None)
        if arm and (alone := _alone(score.get(arm, {}), base, plan)):
            found["alone"] = alone
        moved = None
        if other and "log" in r:
            pairs = [
                (signal[other][s][r["log"]], signal[plan["base"]][s][r["log"]])
                for s in plan["seeds"]
                if r["log"] in signal.get(other, {}).get(s, {})
                and r["log"] in signal.get(plan["base"], {}).get(s, {})
            ]
            if pairs:
                way = 1 if r["expect"] == "higher" else -1
                moved = _clear([way * (a - b) for a, b in pairs])
                a, b = (statistics.fmean(x) for x in zip(*pairs, strict=True))
                found["signal"] = {"with_change": number(a), "without": number(b), "as_expected": moved}
        if not real or not arm:
            continue
        gained, lacking = apart(score.get(arm, {}), base), apart(top, score.get(arm, {}))
        if len(gained) < 3:
            continue
        both = [s for s in plan["seeds"] if s in score[arm] and s in base and s in top]
        share = statistics.fmean(gained) / statistics.fmean([sign * (top[s] - base[s]) for s in both])
        found["share"] = number(share)
        if share >= MOST and _clear(gained):
            found["status"] = SUPPORTED if moved else UNCLEAR
        elif share <= LITTLE and _clear(lacking) and (moved or "log" not in r):
            found["status"] = RULED_OUT
        found["because"] = _because(found, moved)
    explained = {r["of"] for r in out["reasons"] if r["status"] == HOW}
    for r in out["reasons"]:
        if r["status"] == UNCLEAR and r["run"] in explained:
            r["status"] = CARRIES
    out["conclusion"] = _conclusion(out)
    return out


def _alone(arm: dict[Any, float], base: dict[Any, float], plan: dict[str, Any]) -> dict[str, Any] | None:
    """What this change does to the base version by itself, if it is more than luck would give."""
    way = 1 if plan["better"] == "higher" else -1
    gain = [way * (arm[s] - base[s]) for s in plan["seeds"] if s in arm and s in base]
    if len(gain) < 3:
        return None
    effect = HELPS if _clear(gain, T975) else HURTS if _clear([-x for x in gain], T975) else "no clear effect"
    mean = statistics.fmean(gain)
    return {"effect": effect, "by": number(abs(mean)), "gain": number(mean)}


def _how(
    r: dict[str, Any], seeds: list[Any], score: dict[str, Any], numbers: dict[str, Any]
) -> dict[str, Any]:
    """Does the change named in ``of`` work through this one effect?"""

    def open_(because: str, **more: Any) -> dict[str, Any]:
        return {"status": NOT_SETTLED, "because": because, **more}

    both = [s for s in seeds if all(s in score[k] for k in score)]
    if len(both) < 3:
        return open_("Fewer than 3 seeds can be compared.")
    gain = [score["of"][s] - score["base"][s] for s in both]
    sign = 1 if statistics.fmean(gain) >= 0 else -1
    if not _clear([sign * x for x in gain], T975):
        return open_(
            f"{r['of']} alone makes no difference larger than luck would give, so there is nothing to split."
        )
    a, b = ("of", "run") if r.get("hold") else ("run", "base")  # what this effect gives
    through = [sign * (score[a][s] - score[b][s]) for s in both]
    rest = [sign * x - y for x, y in zip(gain, through, strict=True)]
    share = statistics.fmean(through) / abs(statistics.fmean(gain))
    out: dict[str, Any] = {"share": number(share)}
    logged = [s for s in both if all(s in numbers[k] for k in numbers)]
    if len(logged) < 3:
        return open_(f"{r['log']} was not recorded in enough runs, so the side run cannot be checked.", **out)
    level = {k: statistics.fmean(numbers[k][s] for s in logged) for k in numbers}
    out["signal"] = {
        "without": number(level["base"]),
        "with_change": number(level["of"]),
        "side": number(level["run"]),
    }
    seen = f"{r['log']}: {fmt(level['base'])} before, {fmt(level['of'])} with {r['of']}, {fmt(level['run'])} in {r['run']}"
    moves = [numbers["of"][s] - numbers["base"][s] for s in logged]
    up = statistics.fmean(moves) >= 0
    if not _clear([x if up else -x for x in moves], T975):
        return open_(f"{r['of']} did not clearly change the number ({seen}).", **out)
    if r.get("expect") not in (None, "higher" if up else "lower"):
        seen += f"; it was expected to be {r['expect']}"
    aim = level["base"] if r.get("hold") else level["of"]
    if abs(level["run"] - aim) > LITTLE * abs(level["of"] - level["base"]):
        return open_(f"The side run did not bring the number to where it should be ({seen}).", **out)
    kind = "Without this effect, the change loses" if r.get("hold") else "This effect alone gives"
    text = f"{kind} {100 * share:.0f}% of what {r['of']} gives ({seen})."
    if share >= MOST and _clear(through):
        return {"status": HOW, "because": text, **out}
    if share <= LITTLE and _clear(rest):
        return {"status": NOT_HOW, "because": text, **out}
    return open_(text + " That is not enough to say yes or no.", **out)


def _difference(plan: dict[str, Any], sign: int, gap: float) -> str:
    """Which version did better, in words."""
    ahead = (sign > 0) == (plan["better"] == "higher")
    against = plan["against"] if isinstance(plan["against"], str) else "the score hoped for"
    return f"{against} is {'better' if ahead else 'worse'} than {plan['base']} by {fmt(abs(gap))}."


def _judge(r: dict[str, Any], real: bool) -> dict[str, Any]:
    """What can be said of a reason before its side run is read."""
    if not real:
        return {"status": NOT_SETTLED, "because": "The difference itself is not larger than luck would give."}
    if not r.get("run"):
        return {
            "status": HINT,
            "because": "No side run made only this change, so the log can show that it came along with the result, "
            "not that it caused it.",
        }
    return {"status": NOT_SETTLED, "because": "Fewer than 3 seeds of its side run can be compared."}


def _because(r: dict[str, Any], moved: bool | None) -> str:
    share = f"This change alone gave {100 * r['share']:.0f}% of the difference"
    s = r.get("signal")
    if "log" not in r:
        seen = ""
    elif s is None:
        seen = f", and {r['log']} was not recorded"
    else:
        verb = "changed as expected" if moved else "did not clearly change as expected"
        seen = f", and {r['log']} {verb} ({fmt(s['without'])} to {fmt(s['with_change'])})"
    end = "" if r["status"] != NOT_SETTLED else " That is not enough to say yes or no."
    return f"{share}{seen}.{end}"


def _conclusion(out: dict[str, Any]) -> str:
    how = "".join(
        f" How {r['of']} works: {r['title']}: {r['status']}."
        for r in out["reasons"]
        if r["status"] in (HOW, NOT_HOW)
    )
    out = {**out, "reasons": [r for r in out["reasons"] if "of" not in r]}
    how += _rescue(out)
    if not out["difference_is_real"]:
        return "The versions do not differ by more than luck would give with these seeds." + how
    by = {
        s: [r["title"] for r in out["reasons"] if r["status"] == s]
        for s in (SUPPORTED, CARRIES, UNCLEAR, RULED_OUT)
    }
    if by[SUPPORTED]:
        text = "Supported: " + "; ".join(by[SUPPORTED]) + "."
    elif by[CARRIES]:
        text = "One change carries most of it: " + "; ".join(by[CARRIES] + by[UNCLEAR]) + "."
    elif by[UNCLEAR]:
        text = "One change carries most of it, but how it works is not shown: " + "; ".join(by[UNCLEAR]) + "."
    elif not out["reasons"]:
        text = ""
    elif len(by[RULED_OUT]) == len(out["reasons"]):
        text = "No change in the map does it alone: it takes several together, or something the map does not name."
    else:
        text = "The difference is real, but none of the reasons in the map is shown to carry it."
    text = f"{out['difference']} {text}".strip()
    return (
        text + how + (f" Ruled out as the main reason: {'; '.join(by[RULED_OUT])}." if by[RULED_OUT] else "")
    )


def _rescue(out: dict[str, Any]) -> str:
    """A version that is no better can hold a change that is: say so, or a good idea is thrown away with it."""
    by = {e: [r for r in out["reasons"] if r.get("alone", {}).get("effect") == e] for e in (HELPS, HURTS)}
    if out["new_is_better"] and not by[HURTS]:
        return ""
    text = ""
    for effect, found in by.items():
        if found:
            text += f" {effect.capitalize()} when made alone: "
            text += ", ".join(f"{r['run']} (by {fmt(r['alone']['by'])})" for r in found) + "."
    if by[HELPS]:
        text += " Try a version with only what helps, on new seeds, before dropping it."
    return text


# ---------------------------------------------------------------------------------------------- output
def before(plan: dict[str, Any]) -> str:
    plan = check_plan(plan)
    lines = [f"# {plan['question']}", ""]
    for r in plan["reasons"]:
        lines.append(f"- **{r['title']}**")
        if r.get("earlier"):
            lines.append(f"  - From earlier maps: {r['earlier']}")
        if "log" in r:
            lines.append(
                f"  - Log `{r['log']}`." + (f" If true, it is {r['expect']}." if "expect" in r else "")
            )
        if "of" in r:
            part = "without this effect" if r.get("hold") else "with only this effect"
            lines.append(f"  - Shows how `{r['of']}` works: compares it with a run {part}.")
        if r.get("run"):
            lines.append(f"  - Side run `{r['run']}`: {r['change']}. Can be concluded.")
        else:
            lines.append("  - No side run: this can only become a hint.")
    names = runs_needed(plan)
    lines += ["", f"Runs: {len(names) * len(plan['seeds'])} ({', '.join(names)}; seeds {plan['seeds']})."]
    return "\n".join(lines) + "\n"


def after(result: dict[str, Any]) -> str:
    lines = [f"# {result['question']}", "", result["conclusion"], ""]
    for r in result["reasons"]:
        alone = r.get("alone")
        does = (
            f" This side run {alone['effect']} compared with the base version, by {fmt(alone['by'])}."
            if alone and alone["effect"] in (HELPS, HURTS)
            else ""
        )
        lines.append(f"- **{r['title']}**: {r['status']}. {r['because']}{does}")
    lines += ["", "| Run | " + "Mean score | Every seed |", "|---|---|---|"]
    for name, s in result["scores"].items():
        lines.append(f"| {name} | {fmt(statistics.fmean(s.values()))} | {', '.join(map(fmt, s.values()))} |")
    lines += [f"\nNote: {p}." for p in result["problems"]]
    lines += [f"\nSetup: {result['setup']}"] if result["setup"] else []
    lines += ["", "This holds for the setup that was run, and only for the reasons that the map names."]
    return "\n".join(lines) + "\n"


def to_html(plan: dict[str, Any], result: dict[str, Any] | None = None) -> str:
    page = (Path(__file__).parent / "reason_map.html").read_text(encoding="utf-8")
    data = json.dumps({"plan": check_plan(plan), "result": result}).replace("</", "<\\/")
    return page.replace("/*MAP*/null", data)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="python -m hypotrek.why", description="Why did we get this result?")
    p.add_argument("plan", help="The plan, a JSON file written before the runs")
    p.add_argument("runs", nargs="*", help="A .csv or .jsonl table of results, or recorded run folders")
    args = p.parse_args(argv)
    path = Path(args.plan)
    try:
        try:
            plan = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise HypoTrekError(f"Cannot read the plan {path}: {e}") from e
        result = conclude(plan, args.runs) if args.runs else None
        text = after(result) if result else before(plan)
        path.with_suffix(".html").write_text(to_html(plan, result), encoding="utf-8")
        if result:
            path.with_suffix(".md").write_text(text, encoding="utf-8")
        print(text + f"\nMap: {path.with_suffix('.html')}")
    except HypoTrekError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
