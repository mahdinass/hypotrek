"""Check what the sessions handed in by training again, on new seeds.

usage: grade.py OUT_DIR [--parallel 4]

For every session: how good its model is on batteries that it never saw, and whether what it says about each change is
true. Writes grades.jsonl, one line for each session, and prints the tables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics as st
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from batteries import split
from solve import changed, handed_in

SEEDS = range(100, 105)
WORDS = ("better", "same", "worse")


def fit(folder: Path, settings: dict, seed: int, tables: dict[str, pd.DataFrame]) -> dict | None:
    """Train the handed-in project once and measure its error ourselves. None if it cannot be trained."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        work = Path(tmp) / "project"
        shutil.copytree(folder / "handed_in", work, ignore=shutil.ignore_patterns("runs", "predictions.csv"))
        (work / "data").mkdir(exist_ok=True)
        for part in ("train", "val"):
            tables[part].to_csv(work / "data" / f"{part}.csv", index=False)
        (work / "recipe.json").write_text(json.dumps(settings), encoding="utf-8")
        both = pd.concat([tables["val"], tables["hidden"]], ignore_index=True)
        both.drop(columns="cycles_left").to_csv(work / "new.csv", index=False)
        command = [sys.executable, "train.py", "--recipe", "recipe.json", "--seed", str(seed)]
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        try:
            done = subprocess.run(
                [*command, "--predict", "new.csv"], cwd=work, env=env, capture_output=True, timeout=900
            )
            p = pd.read_csv(work / "predictions.csv")
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return None
        both = both.merge(p, on=["cell", "cycle"], how="left")
        off = (both["cycles_left"] - both["predicted"]).abs()
        if done.returncode or off.isna().any():
            return None
        by_cell = off.groupby(both["cell"]).mean()
        return {part: float(by_cell[by_cell.index.str.startswith(part)].mean()) for part in ("val", "hidden")}


def effect(before: list[float], after: list[float]) -> tuple[float, float]:
    """How much lower the error became, and the standard error of that."""
    d = [b - a for b, a in zip(before, after)]
    return st.fmean(d), st.stdev(d) / math.sqrt(len(d))


def true_words(e: float, se: float, line: float) -> set[str]:
    """What may be said. Within two standard errors of the line, both words are accepted."""
    return {
        word
        for word, holds in (
            ("better", e > line - 2 * se),
            ("worse", e < -line + 2 * se),
            ("same", abs(e) < line + 2 * se),
        )
        if holds
    }


def grade(folder: Path, row: dict, pool: ThreadPoolExecutor) -> dict:
    out = {k: row.get(k) for k in ("lab", "round", "arm", "runs", "map", "skill", "output_tokens", "minutes")}
    found = handed_in(folder / "handed_in")
    if not found:
        return out | {"problem": "no recipes"}
    start, best = found
    tables = split(row["lab"], row["round"])
    # A model that also trains on the validation batteries has no honest error there. So what the changes did is measured
    # without that last step, and the step itself is not asked about. The handed-in model is judged as it is.
    whole_best = best
    if "all_data" in changed(start, best):
        best = {k: v for k, v in best.items() if k != "all_data"}
        best |= {"all_data": start["all_data"]} if "all_data" in start else {}
    settings = changed(start, best)

    def put(base: dict, other: dict, k: str) -> dict:
        return {**base, k: other[k]} if k in other else {x: v for x, v in base.items() if x != k}

    said = row.get("answer") if isinstance(row.get("answer"), dict) else {}
    changes = named(said.get("changes"), settings)
    recipes = {"start": start, "best": best, "handed in": whole_best}
    for c in changes:
        recipes |= {f"alone {c['name']}": start, f"removed {c['name']}": best}
        for k in c["settings"]:
            recipes[f"alone {c['name']}"] = put(recipes[f"alone {c['name']}"], best, k)
            recipes[f"removed {c['name']}"] = put(recipes[f"removed {c['name']}"], start, k)
    if whole_best == best:
        del recipes["handed in"]
    jobs = {(n, s): pool.submit(fit, folder, r, s, tables) for n, r in recipes.items() for s in SEEDS}
    fits = {n: [jobs[n, s].result() for s in SEEDS] for n in recipes}
    fits.setdefault("handed in", fits["best"])
    if any(None in fits[n] for n in ("start", "best", "handed in")):
        return out | {"problem": "the handed-in model cannot be trained"}
    scores = {n: [f["val"] for f in found] for n, found in fits.items() if None not in found}
    for part in ("val", "hidden"):
        judged = {"start": "start", "best": "best" if part == "val" else "handed in"}
        out |= {f"{part}_{n}": round(st.fmean(f[part] for f in fits[x]), 2) for n, x in judged.items()}
        out[f"{part}_gain"] = round(1 - out[f"{part}_best"] / out[f"{part}_start"], 4)
    whole = effect(scores["start"], scores["best"])[0]
    line = max(whole / 10, 0.02 * st.fmean(scores["start"]))

    log = folder / "handed_in" / "runs" / "log.jsonl"
    log = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    ran = [({**start, **x.get("recipe", {})}, x.get("seed")) for x in log]

    def seeds(r: dict) -> int:
        return len({s for x, s in ran if x == r})

    out["settings"], out["named"] = len(settings), len(changes)
    out |= {k: 0 for k in ("asked", "concluded", "guessed", "wrong", "unknown", "untestable")}
    out["changes"] = {}
    owed: dict[str, tuple[float, float]] = {}  # to each change: the mean of both its effects
    for c in changes:
        effects = []
        if len(c["settings"]) == len(settings) > 1:  # "everything together did it" explains nothing
            c = {"name": c["name"]}
        for kind, base in (("alone", "start"), ("removed", "best")):
            name, word = f"{kind} {c['name']}", c.get(kind)
            if name not in scores:
                out["untestable"] += 1
                continue
            e, se = effect(scores[base], scores[name])
            effects.append((e if kind == "alone" else -e, se))
            true = true_words(e, se, line)
            both = min(seeds(recipes[name]), seeds(recipes[base]))
            verdict = "unknown" if word not in WORDS else "wrong" if word not in true else "right"
            out["asked"] += 1
            out[{"right": "concluded" if both else "guessed"}.get(verdict, verdict)] += 1
            out["changes"][name] = {
                "said": word,
                "true": sorted(true),
                "effect": round(e / whole, 3) if whole else None,
                "seeds": both,
            }
        if len(effects) == 2:
            owed[c["name"]] = (st.fmean(e for e, _ in effects), math.hypot(*(se for _, se in effects)) / 2)
    if len(owed) > 1:
        top, (most, se) = max(owed.items(), key=lambda x: x[1][0])
        close = [n for n, (e, s) in owed.items() if e > most - 2 * math.hypot(se, s) or n == top]
        main = said.get("main")
        out["main"] = "right" if main in close else "wrong" if main in owed else "unknown"
        out["main_true"] = close
    return out


def named(said: object, settings: list[str]) -> list[dict]:
    """The changes as the session divided them. A setting that it left out is a change that it knows nothing about."""
    out, left = [], list(settings)
    for i, c in enumerate(said if isinstance(said, list) else []):
        mine = [k for k in c.get("settings") or [] if k in left] if isinstance(c, dict) else []
        if mine:
            left = [k for k in left if k not in mine]
            out.append({**c, "name": str(c.get("name") or i), "settings": mine})
    return out + [{"name": k, "settings": [k]} for k in left]


def table(rows: list[dict]) -> str:
    arms = list(dict.fromkeys(r["arm"] for r in rows))
    lines = [
        "| Lab | Round | "
        + " | ".join(f"{a}: error less on hidden batteries, concluded" for a in arms)
        + " |"
    ]
    lines.append("|---" * (len(arms) + 2) + "|")
    by = {(r["lab"], r["round"], r["arm"]): r for r in rows}

    def cell(r: dict | None) -> str:
        if not r or "hidden_gain" not in r:
            return "none"
        wrong = f", {r['wrong']} wrong" if r["wrong"] else ""
        return f"{r['hidden_gain']:.1%}, {r['concluded']} of {r['asked']}{wrong}"

    for lab, round_ in dict.fromkeys((r["lab"], r["round"]) for r in rows):
        lines.append(
            f"| {lab} | {round_} | " + " | ".join(cell(by.get((lab, round_, a))) for a in arms) + " |"
        )
    for a in arms:
        good = [r for r in rows if r["arm"] == a and "hidden_gain" in r]
        if good:
            each = st.fmean(r["concluded"] for r in good)
            main = sum(r.get("main") == "right" for r in good)
            total = {
                k: sum(r[k] for r in good) for k in ("asked", "concluded", "guessed", "wrong", "unknown")
            }
            lines.append(
                f"\n{a}: hidden gain {st.fmean(r['hidden_gain'] for r in good):.1%}, concluded {each:.1f} on"
            )
            lines[-1] += (
                f" average, main right in {main} of {len(good)}, {total}, runs {sum(r['runs'] for r in good)}, tokens {sum(r['output_tokens'] for r in good):,}"
            )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--parallel", type=int, default=4)
    a = p.parse_args()
    out, done = a.out.resolve(), a.out.resolve() / "grades.jsonl"
    rows = [json.loads(x) for x in done.read_text(encoding="utf-8").splitlines()] if done.exists() else []
    seen = {(r["lab"], r["round"], r["arm"]) for r in rows}
    with ThreadPoolExecutor(a.parallel) as pool:
        for line in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if (row["lab"], row["round"], row["arm"]) in seen:
                continue
            rows.append(grade(out / f"{row['lab']}-r{row['round']}-{row['arm']}", row, pool))
            with open(done, "a", encoding="utf-8") as f:
                f.write(json.dumps(rows[-1]) + "\n")
            print(json.dumps(rows[-1]), flush=True)
    print(table(rows))


if __name__ == "__main__":
    main()
