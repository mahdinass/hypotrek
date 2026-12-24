"""The brain: what a project has concluded, and under which conditions, as plain notes for people and agents.

A conclusion holds for the setup in which it was tested. When the data, the model or a setting changes, it may stop
being true, and notes that do not say so mislead. So every note keeps its setup, and is compared with today's:

    python -m hypotrek.brain save why.json results.csv --setup setup.json    # after the runs of a reason map
    python -m hypotrek.brain check --setup setup.json                        # before planning anything new
    python -m hypotrek.brain next --setup setup.json --log base.csv --metric val_acc    # what to try, from all notes

``setup.json`` is one flat object with everything that could matter for the base version: its settings, the size and
the source of the data, the kind of model. The notes are Markdown files in ``brain/`` (a folder Obsidian can open).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any

from hypotrek.causes import fmt
from hypotrek.errors import HypoTrekError

HOLDS, RECHECK = "holds here", "check again"
MARK = "<!-- hypotrek "
MAX_NAMED = 6
MANY = 6  # from this many other setups, the adviser can learn


def read_setup(path: str | Path) -> dict[str, Any]:
    try:
        setup = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise HypoTrekError(f"Cannot read the setup {path}: {e}") from e
    if not isinstance(setup, dict) or not setup or any(isinstance(v, dict | list) for v in setup.values()):
        raise HypoTrekError('A setup is one flat JSON object, such as {"train_rows": 5000, "lr": 0.001}.')
    return setup


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "note"


def base_log(runs: list[str | Path], name: str | None, seeds: list[Any] | None = None) -> dict[str, Any]:
    """What the base version logged, over its seeds. Without a name, the results may hold only one version."""
    from hypotrek.adviser import shape
    from hypotrek.why import _read

    found = _read(runs)
    versions = {n for _, n, _, _ in found}
    if name is None and len(versions) > 1:
        raise HypoTrekError(
            f"Say with --base which version is today's: {', '.join(sorted(map(str, versions)))}."
        )
    return shape([y for _, n, s, y in found if name in (None, n) and (seeds is None or s in seeds)])


def save(
    plan: dict[str, Any],
    result: dict[str, Any],
    setup: dict[str, Any],
    brain: str | Path,
    log: dict[str, Any] | None = None,
) -> list[Path]:
    """One note for every change that was run alone. The same change in the same setup replaces its older note.

    ``log`` is what the base version logged (``base_log``). The adviser compares it with later base versions.
    """
    folder = Path(brain)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for r in result["reasons"]:
        if not r.get("alone"):
            continue
        note = {
            "change": r["change"],
            "run": r["run"],
            "effect": r["alone"]["effect"],
            "by": r["alone"]["by"],
            "gain": r["alone"]["gain"],
            "metric": plan["metric"],
            "seeds": len(plan["seeds"]),
            "date": time.strftime("%Y-%m-%d"),
            "setup": setup,
            "log": log or {},
        }
        key = hashlib.sha256(json.dumps([r["run"], setup], sort_keys=True).encode()).hexdigest()[:6]
        path = folder / f"{_slug(r['run'])}-{key}.md"
        lines = [f"# {_says(note)}", "", f"{r['change']}. {r['because']}", ""]
        lines += [f"From the question: {result['question']} {result['conclusion']}", ""]
        lines += [f"Tested on {note['date']} with {note['seeds']} seeds. It holds for this setup:", ""]
        lines += [f"- {k}: {v}" for k, v in setup.items()]
        data = json.dumps(note).replace("--", "-\\u002d")  # two dashes would end the comment
        path.write_text("\n".join(lines) + f"\n\n{MARK}{data} -->\n", encoding="utf-8")
        out.append(path)
    return out


def _says(note: dict[str, Any]) -> str:
    if note["effect"] == "no clear effect":
        return f"{note['run']}: no clear effect on {note['metric']}"
    return f"{note['run']}: {note['effect']}, {note['metric']} by {fmt(note['by'])}"


def notes(brain: str | Path) -> list[dict[str, Any]]:
    out = []
    for path in sorted(Path(brain).glob("*.md")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if MARK in text:
            try:
                out.append(json.loads(text.rsplit(MARK, 1)[1].split(" -->")[0]) | {"file": path.name})
            except ValueError:
                continue  # edited by hand beyond reading; the text is still there for people
    return out


def check(brain: str | Path, setup: dict[str, Any]) -> list[dict[str, Any]]:
    """Every conclusion against today's setup, the ones that need a new test first."""
    out = []
    for n in notes(brain):
        then = n["setup"]
        differs = {k: (then[k], setup[k]) for k in then if k in setup and then[k] != setup[k]}
        missing = sorted(
            then.keys() ^ setup.keys()
        )  # described only then or only now, so nobody can compare it
        status = RECHECK if differs or not then.keys() & setup.keys() else HOLDS
        out.append({**n, "status": status, "differs": differs, "missing": missing})
    settled = {n["run"] for n in out if n["status"] == HOLDS}
    out = [n for n in out if n["status"] == HOLDS or n["run"] not in settled]  # tested again since
    return sorted(out, key=lambda n: (n["status"] == HOLDS, len(n["differs"])))


def report(found: list[dict[str, Any]]) -> str:
    if not found:
        return "No conclusions saved yet."
    others = {json.dumps(n["setup"], sort_keys=True) for n in found if n["status"] == RECHECK}
    if len(others) >= MANY:  # not a history of this project, but experience from many
        here = [n for n in found if n["status"] == HOLDS]
        asked = "Ask what they say about today's: python -m hypotrek.brain next --setup setup.json --log base.csv --metric NAME"
        more = f"{len(found) - len(here)} more conclusions come from {len(others)} other setups. {asked}"
        return "\n".join([*(f"- {_says(n)}. Holds here. ({n['file']})" for n in here), more])
    lines = []
    for n in found:
        lines.append(f"- {_says(n)}. {n['status'].capitalize()}. ({n['file']})")
        if n["differs"]:
            named = [f"{k} was {a}, now {b}" for k, (a, b) in list(n["differs"].items())[:MAX_NAMED]]
            more = len(n["differs"]) - len(named)
            lines.append(f"  Changed since: {'; '.join(named)}{f'; and {more} more' if more else ''}.")
        if n["missing"]:
            lines.append(f"  Cannot be compared, described only then or only now: {', '.join(n['missing'])}.")
    old = [n for n in found if n["status"] == RECHECK]
    if old:
        lines.append(
            f"\n{len(old)} of {len(found)} were concluded in another setup, so nobody knows today. Settle them first, "
            "with these reasons in why.json and 3 seeds each. Keep the noted value, or the answer is about something "
            "else. If a change is already in today's version, run that version without it and turn the title around."
        )
        for r in {n["run"]: n for n in old}.values():
            reason = {"title": f"{r['run']} still matters today", "run": r["run"], "change": r["change"]}
            lines.append("  " + json.dumps(reason, ensure_ascii=False))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from hypotrek.why import check_plan, conclude

    p = argparse.ArgumentParser(
        prog="python -m hypotrek.brain", description="What this project has concluded"
    )
    sub = p.add_subparsers(dest="do", required=True)
    s = sub.add_parser("save", help="Save the conclusions of a reason map")
    s.add_argument("plan")
    s.add_argument("runs", nargs="+")
    c = sub.add_parser("check", help="Which conclusions hold in this setup, and which need a new test")
    n = sub.add_parser("next", help="What to try next in this setup, learned from all notes")
    n.add_argument("--metric", required=True, help="The score that should improve")
    n.add_argument(
        "--log", nargs="+", default=[], help="Results of today's base version: a table or run folders"
    )
    n.add_argument("--base", help="The name of today's base version in that table, if it holds several")
    n.add_argument("--map", help="Also write the proposals as a reason map, such as why.json")
    n.add_argument("--better", choices=("higher", "lower"), default="higher")
    for x in (s, c, n):
        x.add_argument(
            "--setup", required=True, help="A flat JSON file that describes the base version and the data"
        )
        x.add_argument("--brain", default="brain", help="The folder with the notes")
    a = p.parse_args(argv)
    try:
        setup = read_setup(a.setup)
        if a.do == "save":
            try:
                plan = check_plan(json.loads(Path(a.plan).read_text(encoding="utf-8")))
            except (OSError, ValueError) as e:
                raise HypoTrekError(f"Cannot read the plan {a.plan}: {e}") from e
            log = base_log(a.runs, plan["base"], plan["seeds"])
            saved = save(plan, conclude(plan, a.runs), setup, a.brain, log)
            print(
                "\n".join(f"saved {x}" for x in saved)
                or "Nothing to save: no change was run alone with 3 seeds."
            )
        elif a.do == "next":
            from hypotrek.adviser import advise, draft, tell

            if importlib.util.find_spec("numpy") is None:
                raise HypoTrekError("The adviser needs numpy in this Python: pip install numpy.")
            known = [x for x in notes(a.brain) if x["metric"] == a.metric and "gain" in x]
            found = advise(known, setup, base_log(a.log, a.base) if a.log else {})
            print(tell(found, a.metric, len({json.dumps(x["setup"], sort_keys=True) for x in known})))
            if a.map and any(f["expected"] > 0 for f in found):
                if Path(a.map).exists():
                    raise HypoTrekError(f"{a.map} exists already. Give the new map another name.")
                text = json.dumps(draft(found, a.metric, a.better), indent=2, ensure_ascii=False)
                Path(a.map).write_text(text + "\n", encoding="utf-8")
                print(f"\nDraft of the next map: {a.map}")
        else:
            print(report(check(a.brain, setup)))
    except HypoTrekError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
