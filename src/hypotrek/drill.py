"""Would the logging notice? A fire drill for the checks of a long run, in a few short ones.

A number that is logged to catch a fault can be wrong itself: it may never move, or call out when nothing is wrong. After
the long run it is too late to find out. So cause every fault on purpose in a short run, beside healthy short runs, and
see what the check says:

    {
      "healthy": "healthy", "seeds": [0, 1, 2],
      "checks": [
        {"title": "A layer is not being trained", "log": "min_weight_change", "bad_when": "< 1e-6",
         "run": "frozen_layer", "plant": "Leave the second layer out of the optimizer"}
      ]
    }

    python -m hypotrek.drill drill.json              # before: which short runs are needed
    python -m hypotrek.drill drill.json drills.csv   # after: can each check be trusted?

``healthy`` must be a run in which the faults are known to be absent, if need be on made-up data. The results are a .csv
or .jsonl table with the columns run, seed and the logged numbers (the last row of a run counts), or recorded folders.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from hypotrek.causes import fmt
from hypotrek.errors import HypoTrekError
from hypotrek.failure_map import RULE, holds

WORKS, MISSES, CRIES = "works", "misses the fault", "false alarm"
UNSURE, UNTESTED = "sometimes right", "not tested"
FIELDS = {
    "title": "the fault, in one sentence",
    "log": "the number that should notice it",
    "bad_when": "when that number means trouble, such as '> 0' or '< 0.5'",
    "run": "the short run in which the fault was caused on purpose",
    "plant": "how the fault is caused",
}


def check_drill(drill: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(drill, dict) or not isinstance(drill.get("checks"), list) or not drill["checks"]:
        raise HypoTrekError("A drill needs 'checks'. See the top of hypotrek/drill.py for an example.")
    out = {"healthy": "healthy", "seeds": [0, 1, 2], **drill}
    if not isinstance(out["seeds"], list) or len(set(out["seeds"])) < 2:
        raise HypoTrekError("'seeds' needs at least 2 different seeds: one quiet healthy run can be luck.")
    for i, c in enumerate(out["checks"], 1):
        for k, what in FIELDS.items():
            if not isinstance(c, dict) or not isinstance(c.get(k), str) or not c[k].strip():
                raise HypoTrekError(f"Check {i} needs {k!r}: {what}.")
        if not RULE.fullmatch(c["bad_when"]):
            raise HypoTrekError(f"Check {i}: 'bad_when' must look like '> 0', not {c['bad_when']!r}.")
        if c["run"] == out["healthy"]:
            raise HypoTrekError(f"Check {i}: 'run' must be a run with the fault in it, not the healthy one.")
    return out


def judge(drill: dict[str, Any], runs: list[str | Path]) -> list[dict[str, Any]]:
    """For every check: does it call out when the fault is there, and stay quiet when it is not?"""
    from hypotrek.why import _read

    drill = check_drill(drill)
    seen: dict[str, dict[Any, dict[str, float]]] = {}
    for _, name, seed, numbers in _read(runs):
        seen.setdefault(str(name), {})[seed] = {k: y[-1] for k, y in numbers.items() if y}
    out = []
    for c in drill["checks"]:
        there, absent = (
            [x[c["log"]] for s, x in seen.get(n, {}).items() if s in drill["seeds"] and c["log"] in x]
            for n in (c["run"], drill["healthy"])
        )
        called, false = (sum(holds(c["bad_when"], x) for x in v) for v in (there, absent))
        if len(there) < 2 or len(absent) < 2:
            status = UNTESTED
        elif false == len(absent):
            status = CRIES
        elif called == 0:
            status = MISSES
        else:
            status = WORKS if called == len(there) and not false else UNSURE
        ranges = [
            f"{fmt(min(v))} to {fmt(max(v))}" if v and all(map(math.isfinite, v)) else "no usable number"
            for v in (there, absent)
        ]
        why = f"{c['log']} is {ranges[0]} with the fault and {ranges[1]} without it. "
        why += f"It means trouble when {c['bad_when']}: {called} of {len(there)} with, {false} of {len(absent)} without."
        out.append({**c, "status": status, "because": why})
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    p = argparse.ArgumentParser(prog="python -m hypotrek.drill", description="Would the logging notice?")
    p.add_argument("drill", help="The checks and the faults to cause on purpose, a JSON file")
    p.add_argument(
        "runs", nargs="*", help="A .csv or .jsonl table of the short runs, or recorded run folders"
    )
    a = p.parse_args(argv)
    try:
        try:
            drill = check_drill(json.loads(Path(a.drill).read_text(encoding="utf-8")))
        except (OSError, ValueError) as e:
            raise HypoTrekError(f"Cannot read {a.drill}: {e}") from e
        if not a.runs:
            print(
                f"Short runs needed, each with seeds {drill['seeds']}:\n- {drill['healthy']}: nothing wrong"
            )
            for c in drill["checks"]:
                print(
                    f"- {c['run']}: {c['plant']}. Then {c['log']} should be {c['bad_when']}, and not in the healthy run."
                )
            return 0
        found = judge(drill, a.runs)
    except HypoTrekError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for c in found:
        print(f"- {c['title']}: {c['status']}. {c['because']}")
    bad = [c for c in found if c["status"] != WORKS]
    print(
        f"\n{len(found) - len(bad)} of {len(found)} checks can be trusted."
        + (" Repair the others before the long run." if bad else "")
    )
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
