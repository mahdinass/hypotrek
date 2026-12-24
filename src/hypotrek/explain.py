"""Explain a recorded training run: before it starts, after it ends, and against other runs."""

from __future__ import annotations

import json
import math
import re
from math import comb
from pathlib import Path
from typing import Any

from hypotrek.causes import (
    BY_ID,
    CAUSES,
    NOT_RECORDED,
    POSSIBLE,
    RULED_OUT,
    SIGNALS,
    SUPPORTED,
    View,
    fmt,
    median,
    number,
)
from hypotrek.errors import HypoTrekError, NotFoundError
from hypotrek.failure_map import judge_risks

VERDICTS = {
    "worked": "The run met its goal.",
    "explained": "The recorded signals point to a cause.",
    "open": "The recorded signals do not settle it.",
    "unknown": "Every cause HypoTrek knows was checked, and none fits.",
}


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # a killed run can leave half a line at the end
    return rows


def load(path: str | Path) -> View:
    path = Path(path).expanduser()
    if not (path / "run.json").exists():
        raise NotFoundError(
            f"No recorded run in {path}. Record one with hypotrek.recorder.Recorder; its folder holds run.json."
        )
    run = json.loads((path / "run.json").read_text(encoding="utf-8"))
    return View(run, _lines(path / "metrics.jsonl"), _lines(path / "signals.jsonl"))


# ---------------------------------------------------------------------------------------------- before
def preflight(run: str | Path | None = None, recorded: list[str] | None = None) -> dict[str, Any]:
    """Which causes of failure could be told apart afterwards? Reads a short trial run, or takes the
    names of the signals the script records."""
    if (run is None) == (recorded is None):
        raise HypoTrekError("Give either a recorded trial run or the list of signals the script records.")
    if recorded is not None:
        unknown = sorted(set(recorded) - set(SIGNALS))
        if unknown:
            raise HypoTrekError(f"Unknown signals {unknown}. Known signals: {sorted(SIGNALS)}.")
        have, goal, unlogged, unusable = set(recorded), None, [], []
    else:
        view = load(run)
        have, goal = view.available(), view.goal
        # A trial run is short, so a series that has started counts as recorded.
        have |= {"train_loss"} if view.train_loss else set()
        have |= {"val_loss"} if view.val_loss else set()
        unlogged = [r for r in judge_risks(view) if r["status"] == NOT_RECORDED]
        unusable = view.run.get("unusable_risks") or []
    blind = [c for c in CAUSES if not set(c.needs) <= have]
    missing = {s for c in blind for s in c.needs if s not in have}
    add = sorted(missing, key=lambda s: -sum(s in c.needs for c in blind))
    out: dict[str, Any] = {
        "ready": not blind and not unlogged and not unusable,
        "could_explain": [{"id": c.id, "title": c.title} for c in CAUSES if c not in blind],
        "could_not_explain": [
            {"id": c.id, "title": c.title, "missing": [s for s in c.needs if s not in have]} for c in blind
        ]
        + [{"id": r["id"], "title": r["title"], "missing": [r["log"]]} for r in unlogged],
        "add_before_running": [{"signal": s, "how": SIGNALS[s]} for s in add]
        + [
            {"signal": r["log"], "how": f"log this project's own check: rec.log(step, {r['log']}=...)"}
            for r in unlogged
        ]
        + [{"signal": None, "how": f"correct a risk: {problem}"} for problem in unusable],
    }
    if goal is not None and (not goal.get("metric") or goal.get("target") is None):
        out["also"] = (
            'Set goal={"metric": ..., "better": "higher" or "lower", "target": ...}, so that the verdict '
            "knows whether the run worked."
        )
    return out


# ---------------------------------------------------------------------------------------------- after
def _met_goal(v: View) -> bool | None:
    metric, target = v.goal.get("metric"), v.goal.get("target")
    if target is None or metric not in v.metrics:
        return None
    last = v.metrics[metric][-1][1]
    if not math.isfinite(last):
        return False
    return last <= number(target) if v.goal.get("better") == "lower" else last >= number(target)


def explain(path: str | Path) -> dict[str, Any]:
    """The verdict on one recorded run."""
    v = load(path)
    have, met = v.available(), _met_goal(v)
    found: dict[str, dict[str, Any]] = {}
    for c in CAUSES:
        missing = [s for s in c.needs if s not in have]
        if missing:
            status, facts = NOT_RECORDED, ["Not recorded: " + ", ".join(missing) + "."]
        else:
            status, facts = c.rule(v)
        found[c.id] = {"id": c.id, "title": c.title, "status": status, "evidence": facts, "test": c.test}

    # What the project itself warned about comes first: it is more specific than the general table.
    found = {r["id"]: r for r in judge_risks(v)} | found

    def with_status(status: str) -> list[dict[str, Any]]:
        return [f for f in found.values() if f["status"] == status]

    supported = with_status(SUPPORTED)
    side_effects: dict[str, list[str]] = {}
    for f in supported:
        for other in BY_ID[f["id"]].produces:
            if found[other]["status"] in (SUPPORTED, POSSIBLE):
                side_effects.setdefault(other, []).append(f["id"])
    causes = [f for f in supported if f["id"] not in side_effects] or supported
    symptoms = [f for f in found.values() if f["id"] in side_effects and f not in causes]
    possible = [f for f in with_status(POSSIBLE) if f["id"] not in side_effects]
    unseen = with_status(NOT_RECORDED)

    if met:
        verdict = "worked"
    elif causes:
        verdict = "explained"
    elif possible or unseen:
        verdict = "open"
    else:
        verdict = "unknown"
    out: dict[str, Any] = {
        "verdict": verdict,
        "meaning": VERDICTS[verdict],
        "goal": v.goal,
        "goal_met": met,
        "status": v.run.get("status"),
        "error": v.run.get("error"),
        "causes": [] if met else causes,
        "warnings": causes + [f for f in possible if "log" in f] if met else [],
        "side_effects": [{**f, "follows_from": side_effects.get(f["id"], [])} for f in symptoms],
        "still_possible": possible,
        "not_recorded": unseen,
        "ruled_out": with_status(RULED_OUT),
        "next_test": _next_test(verdict, causes, possible, unseen),
    }
    if met:  # the rest describes ways to fail
        out["side_effects"], out["still_possible"] = [], []
    if verdict == "explained":
        out["caution"] = (
            "This is the best match to the recorded signals, not proof. The next test is what confirms it."
        )
    if met is None:
        out["note"] = "The run has no goal with a target, so HypoTrek cannot say whether it worked."
    return out


def _next_test(
    verdict: str, causes: list[dict[str, Any]], possible: list[dict[str, Any]], unseen: list[dict[str, Any]]
) -> str | None:
    if verdict == "worked":
        return None
    if causes:
        return causes[0]["test"]
    if possible:
        return possible[0]["test"]
    if unseen:
        needed = sorted({s for f in unseen for s in ([f["log"]] if "log" in f else BY_ID[f["id"]].needs)})
        return "Repeat a short run with everything recorded: " + ", ".join(needed) + "."
    return (
        "Try to fit 100 training rows perfectly. If that fails, the fault is in the model or the training "
        "code; if it works, look at the data and the evaluation."
    )


# ---------------------------------------------------------------------------------------------- against others
def _series(v: View) -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list[tuple[int, float]]] = {}
    for r in v.updates:
        for i, layer in enumerate(r["layers"], 1):
            for key in ("in_inactive", "in_rank", "in_variation", "grad_norm", "update_ratio", "weight_norm"):
                if layer.get(key) is not None:
                    out.setdefault(f"{r['model']} layer {i} {key}", []).append(
                        (r["update"], number(layer[key]))
                    )
        for key in ("mean_abs", "sd_between_samples"):
            if (r.get("output") or {}).get(key) is not None:
                out.setdefault(f"{r['model']} output {key}", []).append(
                    (r["update"], number(r["output"][key]))
                )
    return out


def compare(weak: list[str | Path], good: list[str | Path]) -> dict[str, Any]:
    """Which signals put every weak run on one side of every good run, and since when?"""
    if not weak or not good:
        raise HypoTrekError("Give at least one weak run and one good run.")
    groups = [[_series(load(p)) for p in paths] for paths in (weak, good)]
    names = set.intersection(*(set(s) for g in groups for s in g))
    end = min(s[n][-1][0] for g in groups for s in g for n in names) if names else 0

    def split(name: str, start: float, stop: float) -> tuple[float, list[float], list[float]] | None:
        w, g = ([median([x for u, x in s[name] if start <= u <= stop]) for s in group] for group in groups)
        if not all(math.isfinite(x) for x in w + g):
            return None
        gap = max(min(w) - max(g), min(g) - max(w))
        scale = median([abs(x) for x in w + g]) or max(abs(x) for x in w + g)
        return (gap / scale if scale else 0.0), w, g

    found = []
    for name in sorted(names):
        late = split(name, 0.7 * end, end)
        if late is None or late[0] <= 0:
            continue
        gap, w, g = late
        higher = min(w) > max(g)
        since = end
        for tenth in range(9, -1, -1):  # walk back while the same order holds
            earlier = split(name, end * tenth / 10, end * (tenth + 1) / 10)
            if earlier is None or earlier[0] <= 0 or (min(earlier[1]) > max(earlier[2])) != higher:
                break
            since = round(end * tenth / 10)
        found.append({"signal": name, "weak": w, "good": g, "gap": gap, "since_update": since})
    found.sort(key=lambda f: -f["gap"])
    n, k = len(weak) + len(good), len(weak)
    chance = min(1.0, 2 / comb(n, k))
    return {
        "compared_signals": len(names),
        "separating_signals": len(found),
        "expected_by_luck": round(chance * len(names), 1),
        "reading": (
            f"With {k} weak and {n - k} good runs, about {chance:.0%} of signals that have nothing to do with "
            "the problem would also separate the two groups. Treat these as leads to test, not as causes."
        ),
        "leads": found[:15],
    }


# ---------------------------------------------------------------------------------------------- notes
def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-") or "run"


def to_markdown(result: dict[str, Any], name: str) -> str:
    """The verdict as a note that opens in Obsidian and reads well anywhere else."""
    ids = [c["id"] for c in result["causes"]]
    out = [
        "---",
        "type: run",
        f"verdict: {result['verdict']}",
        f"causes: [{', '.join(ids)}]",
        "---",
        f"# {name}",
        "",
        f"**{result['meaning']}**" + (f" It ended with: {result['error']}" if result.get("error") else ""),
        "",
    ]

    def section(title: str, items: list[dict[str, Any]], tests: bool = False) -> None:
        if not items:
            return
        out.append(f"## {title}\n")
        for f in items:
            out.append(f"- **{f['title']}.** {' '.join(f['evidence'])}")
            if tests:
                out.append(f"  - To confirm: {f['test']}")
        out.append("")

    if result["verdict"] != "worked":
        section("Most likely cause" if len(ids) == 1 else "Most likely causes", result["causes"], tests=True)
        section("Probably side effects of that", result["side_effects"])
        section("Still possible", result["still_possible"], tests=not ids)
        section("Could not be checked", result["not_recorded"])
        if result["next_test"]:
            out += ["## Next test", "", result["next_test"], ""]
    section("It worked, but look at this", result["warnings"], tests=True)
    section("Ruled out", result["ruled_out"])
    for key in ("caution", "note"):
        if result.get(key):
            out += [f"_{result[key]}_", ""]
    return "\n".join(out).rstrip() + "\n"


def write_note(path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(path).expanduser()
    result = explain(path)
    note = path / "verdict.md"
    note.write_text(to_markdown(result, _slug(path.resolve().name)), encoding="utf-8")
    return result, note


def summary(result: dict[str, Any], note: str | Path) -> str:
    """A few lines for the end of a training log, where whoever started the run will look."""
    out = [f"HypoTrek: {result['verdict']}. {result['meaning']}"]
    for f in result["causes"] or result["warnings"]:
        out.append(
            f"  {'Cause' if result['causes'] else 'But look at this'}: {f['title']}. {' '.join(f['evidence'])}"
        )
    if not result["causes"] and result["still_possible"]:
        out.append("  Still possible: " + "; ".join(f["title"] for f in result["still_possible"]) + ".")
    if result["next_test"]:
        out.append(f"  Next test: {result['next_test']}")
    return "\n".join([*out, f"  Evidence: {note}"])


def main(argv: list[str] | None = None) -> int:
    """``python -m hypotrek.explain``: the same as the command line tool, without its dependencies."""
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="python -m hypotrek.explain", description=__doc__)
    p.add_argument("run", nargs="+", help="Folder of a recorded run")
    p.add_argument("--good", nargs="+", help="Good runs to compare with")
    p.add_argument("--map", action="store_true", help="Draw the failure map: map.html, map.canvas")
    p.add_argument(
        "--preflight", action="store_true", help="Before the long run: what could not be explained?"
    )
    args = p.parse_args(argv)
    try:
        if args.good:
            print(json.dumps(compare(args.run, args.good), indent=2))
            return 0
        for run in args.run:
            if args.map:
                from hypotrek.failure_map import write_map

                print("\n".join(str(path) for path in write_map(run)))
            elif args.preflight:
                out = preflight(run)
                print("Ready." if out["ready"] else "Add before the long run:")
                for a in out["add_before_running"]:
                    print(f"  - {a['how']}")
            else:
                result, _ = write_note(run)
                print(to_markdown(result, Path(run).name))
    except HypoTrekError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


__all__ = ["compare", "explain", "fmt", "load", "preflight", "summary", "to_markdown", "write_note"]

if __name__ == "__main__":
    raise SystemExit(main())
