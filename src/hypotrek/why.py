"""Why did we get this result? A map made before the runs, and a conclusion after them.

A result (one version scores better than another, or a model misses its target) has several possible
reasons. Logging alone shows which signals changed along with the result, which is a hint and not a
reason. A reason can be concluded when its own change was also run by itself, beside the others. So the
plan names, for every reason, the number to log and the side run that would settle it:

    {
      "question": "Why does the wide network forecast worse than the narrow one?",
      "metric": "val_error", "better": "lower", "use": "last",
      "worse": "wide", "best": "narrow", "seeds": [0, 1, 2, 3],
      "reasons": [
        {"title": "The wide network takes too large steps",
         "log": "step_size", "expect": "lower",
         "run": "wide_small_steps", "change": "The wide network with a lower learning rate"}
      ]
    }

``best`` is the version that did well, or a number: the score that was hoped for. Every run is recorded
with ``Recorder(..., config={"run": "wide", "seed": 0})``. An optional ``"setup"`` says what was run, for the reader.

    python -m hypotrek.why plan.json              # before: what could be concluded, and what to run
    python -m hypotrek.why plan.json runs/*       # after: the conclusion for every reason
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

from hypotrek.causes import fmt, number
from hypotrek.errors import HypoTrekError

SUPPORTED = "supported"
UNCLEAR = "helps, but not shown why"
RULED_OUT = "ruled out as the main reason"
NOT_SETTLED = "not settled"
HINT = "only a hint"

MOST, LITTLE = 2 / 3, 1 / 3  # share of the difference that a side run must, or must not, bring back
# One-sided 5% points of Student's t by degrees of freedom; between entries the stricter one is used.
T95 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}
T95 |= {15: 1.753, 20: 1.725, 30: 1.697}

REASON = {
    "title": "A possible reason for the result, in one sentence",
    "log": "The number that should change if this is the reason, logged with rec.log(step, name=value)",
    "expect": "higher or lower: how that number should differ from the worse version",
}
SIDE_RUN = {
    "run": "Name of the side run that makes only this change to the worse version",
    "change": "What that side run changes, in one sentence",
}


def check_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Refuse a plan that could not lead to a conclusion, before any time is spent on it."""

    def need(ok: Any, message: str) -> None:
        if not ok:
            raise HypoTrekError(message)

    def text(x: Any) -> bool:
        return isinstance(x, str) and bool(x.strip())

    need(isinstance(plan, dict), "A plan is a JSON object. See the top of hypotrek/why.py for an example.")
    for key in ("question", "metric", "worse"):
        need(text(plan.get(key)), f"The plan needs {key!r}, a text.")
    best = plan.get("best")
    is_number = isinstance(best, int | float) and not isinstance(best, bool) and math.isfinite(best)
    need(text(best) or is_number, "'best' is the version that did well, or the score that was hoped for.")
    need(best != plan["worse"], "'best' and 'worse' must be different versions.")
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
    taken = {plan["worse"], best}
    for i, r in enumerate(reasons, 1):  # type: ignore[arg-type]
        missing = [k for k in REASON if not text(r.get(k))]
        need(not missing, f"Reason {i} needs {', '.join(missing)}. A reason has: {REASON}.")
        need(r["expect"] in ("higher", "lower"), f"Reason {i}: 'expect' must be higher or lower.")
        if r.get("run") is not None:
            need(all(text(r.get(k)) for k in SIDE_RUN), f"Reason {i}: a side run has: {SIDE_RUN}.")
            need(r["run"] not in taken, f"Reason {i}: the side run {r['run']!r} is already used.")
            taken.add(r["run"])
    return out


def runs_needed(plan: dict[str, Any]) -> list[str]:
    names = [plan["worse"], *([plan["best"]] if isinstance(plan["best"], str) else [])]
    return names + [r["run"] for r in plan["reasons"] if r.get("run")]


# ------------------------------------------------------------------------------------------------ after
def _clear(diffs: list[float]) -> bool:
    """Is the mean of these paired differences above zero by more than luck would give?"""
    if len(diffs) < 3:
        return False
    mean, sd = statistics.fmean(diffs), statistics.stdev(diffs)
    if sd == 0:
        return mean > 0
    limit = T95[max(k for k in T95 if k <= len(diffs) - 1)]
    return mean / (sd / math.sqrt(len(diffs))) > limit


def _series(run: str | Path) -> tuple[dict[str, Any], dict[str, list[float]]]:
    from hypotrek.explain import load

    v = load(run)
    return v.run, {k: [y for _, y in points] for k, points in v.metrics.items()}


def conclude(plan: dict[str, Any], runs: list[str | Path]) -> dict[str, Any]:
    """Judge every reason in the plan. ``runs`` are folders written by the recorder."""
    plan = check_plan(plan)
    sign = 1 if plan["better"] == "higher" else -1
    pick = {"last": lambda y: y[-1], "mean": statistics.fmean, "best": max if sign > 0 else min}[plan["use"]]
    score: dict[str, dict[Any, float]] = {}
    signal: dict[str, dict[Any, dict[str, float]]] = {}
    problems = []
    for folder in runs:
        info, metrics = _series(folder)
        config = info.get("config") or {}
        name, seed = config.get("run"), config.get("seed")
        if name not in runs_needed(plan) or seed not in plan["seeds"]:
            problems.append(f"{Path(folder).name} is not in the plan and was left out")
            continue
        if seed in score.get(name, {}):
            raise HypoTrekError(f"Two recorded runs for {name}, seed {seed}. Say which one counts.")
        y = metrics.get(plan["metric"])
        if not y or not math.isfinite(pick(y)):
            problems.append(f"{Path(folder).name} has no usable {plan['metric']}")
            continue
        score.setdefault(name, {})[seed] = pick(y)
        signal.setdefault(name, {})[seed] = {
            r["log"]: statistics.fmean(metrics[r["log"]]) for r in plan["reasons"] if metrics.get(r["log"])
        }
    for name in runs_needed(plan):
        gone = [s for s in plan["seeds"] if s not in score.get(name, {})]
        if gone:
            problems.append(f"no result for {name}, seed {', '.join(map(str, gone))}")

    worse, best = plan["worse"], plan["best"]
    base = score.get(worse, {})
    top = score.get(best, {}) if isinstance(best, str) else dict.fromkeys(base, float(best))

    def apart(a: dict[Any, float], b: dict[Any, float]) -> list[float]:
        return [sign * (a[s] - b[s]) for s in plan["seeds"] if s in a and s in b]

    gap = apart(top, base)
    real = _clear(gap)
    out: dict[str, Any] = {
        "question": plan["question"],
        "setup": plan.get("setup", ""),
        "difference_is_real": real,
        "scores": {
            n: {str(s): number(x) for s, x in v.items()} for n in runs_needed(plan) if (v := score.get(n))
        },
        "problems": problems,
        "reasons": [],
    }
    for r in plan["reasons"]:
        out["reasons"].append({**r, **_judge(r, real)})  # filled in below
        found = out["reasons"][-1]
        arm = r.get("run")
        other = arm or (best if isinstance(best, str) else None)
        moved = None
        if other:
            pairs = [
                (signal[other][s][r["log"]], signal[worse][s][r["log"]])
                for s in plan["seeds"]
                if r["log"] in signal.get(other, {}).get(s, {})
                and r["log"] in signal.get(worse, {}).get(s, {})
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
        elif share <= LITTLE and _clear(lacking) and moved:
            found["status"] = RULED_OUT
        found["because"] = _because(found, moved)
    out["conclusion"] = _conclusion(out)
    return out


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
    if s is None:
        seen = f"{r['log']} was not recorded"
    else:
        verb = "changed as expected" if moved else "did not clearly change as expected"
        seen = f"{r['log']} {verb} ({fmt(s['without'])} to {fmt(s['with_change'])})"
    end = "" if r["status"] != NOT_SETTLED else " That is not enough to say yes or no."
    return f"{share}, and {seen}.{end}"


def _conclusion(out: dict[str, Any]) -> str:
    if not out["difference_is_real"]:
        return "Nothing to explain yet: the difference is not larger than luck would give with these seeds."
    by = {
        s: [r["title"] for r in out["reasons"] if r["status"] == s] for s in (SUPPORTED, UNCLEAR, RULED_OUT)
    }
    if by[SUPPORTED]:
        text = "Supported: " + "; ".join(by[SUPPORTED]) + "."
    elif by[UNCLEAR]:
        text = "A change that helps was found, but not why it helps: " + "; ".join(by[UNCLEAR]) + "."
    else:
        text = "The difference is real, but none of the reasons in the map is shown to carry it."
    return text + (f" Ruled out as the main reason: {'; '.join(by[RULED_OUT])}." if by[RULED_OUT] else "")


# ---------------------------------------------------------------------------------------------- output
def before(plan: dict[str, Any]) -> str:
    plan = check_plan(plan)
    lines = [f"# {plan['question']}", ""]
    for r in plan["reasons"]:
        lines += [f"- **{r['title']}**", f"  - Log `{r['log']}`. If true, it is {r['expect']}."]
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
        lines.append(f"- **{r['title']}**: {r['status']}. {r['because']}")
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
    p.add_argument("runs", nargs="*", help="Folders of the recorded runs")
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
