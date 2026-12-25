"""What each changed setting really does, from separate runs, and how the answers compare.

usage: grade.py OUT_DIR [--parallel 8] [--seeds 10]

The truth is measured with seeds that no session used: the final model, the first one, and the final one with each setting put
back. Every answer that names settings to drop together gets runs of its own. An answer within two standard errors of the
line is right either way. The truth of a case is kept in truth.jsonl and shared by all arms.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics as st
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "real_project"))

from explain import build  # noqa: E402

FIRST_SEED = 5000


def back(final: dict, start: dict, settings: list[str]) -> dict:
    """The final recipe with these settings put back to what they were."""
    out = {k: v for k, v in final.items() if k not in settings or k in start}
    return out | {k: start[k] for k in settings if k in start}


def error(work: Path, recipe: dict, seed: int) -> float | None:
    """One run in a copy that shares code and data, so that its log and files stay apart."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        import shutil

        copy = Path(tmp) / "project"
        shutil.copytree(work, copy)
        (copy / "r.json").write_text(json.dumps(recipe), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        command = [sys.executable, "train.py", "--recipe", "r.json", "--seed", str(seed)]
        try:
            done = subprocess.run(command, cwd=copy, env=env, capture_output=True, timeout=900)
            row = json.loads((copy / "runs" / "log.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            e = float(row["val_error"])
        except (OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired):
            return None
        return e if done.returncode == 0 and math.isfinite(e) else None


def loss(without: list[float | None], full: list[float | None]) -> tuple[float, float] | None:
    """How much worse the model is without something, seed by seed, and the standard error. None if it cannot be trained."""
    if None in without or None in full:
        return None
    d = [a - b for a, b in zip(without, full)]
    return st.fmean(d), st.stdev(d) / math.sqrt(len(d))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument(
        "--cases", type=Path, action="append", required=True, help="where the finished projects are"
    )
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--seeds", type=int, default=10)
    a = p.parse_args()
    out = a.out.resolve()
    rows = [json.loads(x) for x in (out / "sessions.jsonl").read_text(encoding="utf-8").splitlines()]
    kept = out / "truth.jsonl"
    known = {}
    if kept.exists():
        for x in map(json.loads, kept.read_text(encoding="utf-8").splitlines()):
            known[x["case"], tuple(x["back"])] = x["errors"]
    seeds = range(FIRST_SEED, FIRST_SEED + a.seeds)

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
        ThreadPoolExecutor(a.parallel) as pool,
    ):
        works, recipes = {}, {}
        for case in dict.fromkeys(r["case"] for r in rows):
            source = next(c / case for c in a.cases if (c / case).exists())
            works[case] = Path(tmp) / case
            build(source.resolve(), works[case])
            recipes[case] = [
                json.loads((works[case] / "recipes" / f"{n}.json").read_text(encoding="utf-8"))
                for n in ("start", "final")
            ]
        wanted = {}
        for r in rows:
            sets = [(), *((k,) for k in r["settings"]), tuple(sorted(r["settings"]))]
            sets.append(dropped(r))
            for s in sets:
                if (r["case"], s) not in known:
                    start, final = recipes[r["case"]]
                    recipe = back(final, start, list(s))
                    wanted[r["case"], s] = [pool.submit(error, works[r["case"]], recipe, x) for x in seeds]
        print(f"{len(wanted) * len(seeds)} trainings", flush=True)
        with open(kept, "a", encoding="utf-8") as f:
            for key, jobs in wanted.items():
                known[key] = [j.result() for j in jobs]
                f.write(json.dumps({"case": key[0], "back": key[1], "errors": known[key]}) + "\n")
                f.flush()

    grades = []
    for r in rows:
        case, settings = r["case"], r["settings"]
        full = known[case, ()]
        whole = loss(known[case, tuple(sorted(settings))], full)
        line = whole[0] / 10
        said = r.get("answer") if isinstance(r.get("answer"), dict) else {}
        words = said.get("settings") if isinstance(said.get("settings"), dict) else {}
        g = {
            "case": case,
            "arm": r["arm"],
            "runs": r["runs"],
            "minutes": r["minutes"],
            "tokens": r["output_tokens"],
        }
        g |= {
            "settings": len(settings),
            "right": 0,
            "wrong": 0,
            "unknown": 0,
            "whole": round(whole[0], 2),
            "each": {},
        }
        losses = {}
        for k in settings:
            got = loss(known[case, (k,)], full)
            if got is None:
                g["each"][k] = {"said": words.get(k), "true": "cannot be trained"}
                g["settings"] -= 1
                continue
            losses[k] = got
            true = {
                w
                for w, ok in (
                    ("matters", got[0] > line - 2 * got[1]),
                    ("does not matter", got[0] < line + 2 * got[1]),
                )
                if ok
            }
            word = words.get(k)
            verdict = (
                "unknown"
                if word not in ("matters", "does not matter")
                else "right"
                if word in true
                else "wrong"
            )
            g[verdict] += 1
            g["each"][k] = {
                "said": word,
                "true": sorted(true),
                "loss": round(got[0] / whole[0], 3),
                "se": round(got[1] / whole[0], 3),
            }
        top, (most, se) = max(losses.items(), key=lambda x: x[1][0])
        close = [k for k, (e, s) in losses.items() if k == top or e > most - 2 * math.hypot(se, s)]
        g["main"] = (
            "right" if said.get("main") in close else "wrong" if said.get("main") in losses else "unknown"
        )
        g["main_true"] = close
        names = dropped(r)
        got = loss(known[case, names], full)
        ok = bool(names) and got is not None and got[0] < line + 2 * got[1]
        g |= {"drop": len(names), "drop_ok": ok, "drop_loss": round(got[0] / whole[0], 3) if got else None}
        g["dropped"] = len(names) if ok else 0
        grades.append(g)
    (out / "grades.jsonl").write_text("".join(json.dumps(g) + "\n" for g in grades), encoding="utf-8")

    print(
        "\n| Case | Arm | Settings | Right | Wrong | Unknown | Main | Dropped together | Runs | Minutes |\n"
        + "|---" * 10
        + "|"
    )
    for g in grades:
        drop = (
            f"{g['drop']} ({'holds' if g['drop_ok'] else 'does not hold'}, {g['drop_loss']:.0%} lost)"
            if g["drop"] and g["drop_loss"] is not None
            else str(g["drop"])
        )
        cells = [g[k] for k in ("case", "arm", "settings", "right", "wrong", "unknown", "main")]
        print("| " + " | ".join(map(str, [*cells, drop, g["runs"], g["minutes"]])) + " |")
    for arm in dict.fromkeys(g["arm"] for g in grades):
        mine = [g for g in grades if g["arm"] == arm]
        n = sum(g["settings"] for g in mine)
        words = ", ".join(f"{sum(g[k] for g in mine) / n:.0%} {k}" for k in ("right", "wrong", "unknown"))
        main_right = sum(g["main"] == "right" for g in mine)
        held = sum(g["drop_ok"] for g in mine)
        print(
            f"{arm}: {words} of {n} settings; main right in {main_right} of {len(mine)}; drop list holds in {held} of {len(mine)}, {sum(g['dropped'] for g in mine)} settings dropped"
        )


def dropped(r: dict) -> tuple[str, ...]:
    said = r.get("answer") if isinstance(r.get("answer"), dict) else {}
    names = said.get("drop") if isinstance(said.get("drop"), list) else []
    return tuple(sorted(k for k in r["settings"] if k in names))


if __name__ == "__main__":
    main()
