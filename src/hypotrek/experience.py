"""Experience: what earlier projects on the same kind of problem tried, as one page to start the next one from.

    python -m hypotrek.experience earlier/ --metric val_error --better lower --out brain/EXPERIENCE.md --into .

With ``--into`` the first projects on the page are also put into today's project, ready to be trained on its data: their code
in ``inherited/``, and ``inherited.py``, which trains them side by side and gives their predictions (see ``hypotrek.inherited``).

Every folder in ``earlier/`` is a finished project. It needs ``runs/log.jsonl``, with one line for each training run that
holds its settings (``recipe`` or ``config``, a flat object), and its score. ``recipes/start.json`` and ``recipes/best.json``
name the first and the final settings; without them, the first run and the best scoring one are taken. A file
``elsewhere.json`` may say how the final model did on the data of *other* projects, which says more than its own score:

    {"results": [{"place": "lab B", "gain": 0.21}], "trains_on_validation": false}

What those files say is also kept next to the page, in ``EXPERIENCE.json``, and read from there when they are gone.

The page names the projects to start from, what single changes did wherever two runs differed in nothing else, and the
ideas that the best project does not have yet. All of it is a guess for new data, so the page says what to run first.
"""

from __future__ import annotations

import json
import shutil
import statistics as st
from pathlib import Path
from typing import Any

from hypotrek.errors import HypoTrekError

START_FROM, CHANGES, IDEAS = 3, 12, 10
COMMAND = "train.py --recipe {recipe} --seed {seed} --predict {new}"
NOT_CODE = (
    "runs",
    "data",
    "earlier",
    "brain",
    "__pycache__",
    ".git",
    ".claude",
    "*.md",
    "*.csv",
    "elsewhere.json",
)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _flat(x: Any) -> bool:
    return isinstance(x, dict) and bool(x)


def read_project(
    folder: Path, metric: str, sign: int, known: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """A finished project, or None if it has no runs that can be read."""
    try:
        lines = (folder / "runs" / "log.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    start, best = _json(folder / "recipes" / "start.json"), _json(folder / "recipes" / "best.json")
    tried: list[tuple[dict[str, Any], list[float]]] = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        settings = row.get("recipe", row.get("config")) if isinstance(row, dict) else None
        score = row.get(metric) if isinstance(row, dict) else None
        if _flat(settings) and settings.get("all_data"):
            continue  # it was trained on the validation data as well, so its score says nothing
        if not _flat(settings) or isinstance(score, bool) or not isinstance(score, int | float):
            continue
        settings = {**start, **settings} if _flat(start) else settings
        same = next((t for t in tried if t[0] == settings), None)
        if same is None:
            tried.append(same := (settings, []))
        same[1].append(float(score))
    if not tried:
        return None
    best = {k: v for k, v in best.items() if k != "all_data"} if _flat(best) else best
    runs = [(s, st.fmean(x)) for s, x in tried if st.fmean(x) == st.fmean(x)]
    first = start if _flat(start) else runs[0][0]
    final = {**first, **best} if _flat(best) else max(runs, key=lambda r: sign * r[1])[0]
    score_of = {json.dumps(s, sort_keys=True): x for s, x in runs}
    own = [score_of.get(json.dumps(s, sort_keys=True)) for s in (first, final)]
    more = _json(folder / "elsewhere.json") or (known or {}).get(folder.name)
    more = more if isinstance(more, dict) else {}
    return {
        "name": folder.name,
        "runs": runs,
        "count": sum(len(x) for _, x in tried),
        "start": first,
        "best": final,
        "changed": {k: v for k, v in final.items() if first.get(k) != v},
        "own": gain(own[0], own[1], sign) if None not in own else None,
        "elsewhere": [float(r["gain"]) for r in more.get("results") or []],
        "leaks": bool(more.get("trains_on_validation")),
    }


def gain(before: float, after: float, sign: int) -> float | None:
    """How much better, as a share of what it was before."""
    return sign * (after - before) / abs(before) if before else None


def single_changes(projects: list[dict[str, Any]], sign: int) -> list[dict[str, Any]]:
    """What a change did, from every pair of runs in a project that differ in one setting only."""
    found: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for p in projects:
        for i, (a, x) in enumerate(p["runs"]):
            for b, y in p["runs"][i + 1 :]:
                keys = [k for k in {**a, **b} if a.get(k) != b.get(k)]
                if len(keys) != 1:
                    continue
                k = keys[0]
                old, new, before, after = a.get(k), b.get(k), x, y
                if new == p["start"].get(k):  # always seen from today's side
                    old, new, before, after = new, old, y, x
                numbers = all(isinstance(v, int | float) and not isinstance(v, bool) for v in (old, new))
                if bool(old) != bool(new):  # 0, false, null and a missing setting are all "off"
                    what = "switched on" if new else "switched off"
                else:
                    what = ("higher" if new > old else "lower") if numbers else f"{old} to {new}"
                g = gain(before, after, sign)
                if g is not None:
                    found.setdefault((k, what), []).append((p["name"], g))
    out = [
        {
            "setting": k,
            "what": what,
            "pairs": len(x),
            "projects": len({n for n, _ in x}),
            "helped": sum(g > 0 for _, g in x),
            "median": st.median(g for _, g in x),
        }
        for (k, what), x in found.items()
        if len(x) >= 2
    ]
    return sorted(out, key=lambda c: -c["median"])


def rank(projects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The projects to start from: those that did well on other data first, then those that only know their own."""
    fair = [p for p in projects if not p["leaks"]]
    tested = sorted((p for p in fair if p["elsewhere"]), key=lambda p: -st.fmean(p["elsewhere"]))
    return tested + sorted((p for p in fair if not p["elsewhere"]), key=lambda p: -(p["own"] or -1.0))


def _settings(x: dict[str, Any]) -> str:
    return ", ".join(f"{k} {json.dumps(v)}" for k, v in x.items()) or "nothing"


def _read(root: Path, metric: str, sign: int, known: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    if not root.is_dir():
        raise HypoTrekError(f"There is no folder {root} with earlier projects.")
    projects = [
        p for f in sorted(root.iterdir()) if f.is_dir() and (p := read_project(f, metric, sign, known))
    ]
    if not projects:
        raise HypoTrekError(f"No project in {root} has a runs/log.jsonl with settings and {metric}.")
    return projects


def page(folder: str | Path, metric: str, better: str, known: dict[str, Any] | None = None) -> str:
    sign = 1 if better == "higher" else -1
    root = Path(folder)
    projects = _read(root, metric, sign, known)
    order = rank(projects)
    total = sum(p["count"] for p in projects)
    lines = ["# What earlier projects know", ""]
    lines += [
        f"From {len(projects)} projects with {total} training runs. Better means {better} `{metric}`.",
        "",
    ]
    lines += ["## Start from here", ""]
    lines += [
        "The middle (median) of these projects' predictions is the model to beat. A model of your own is judged by what it adds",
        "to that. `python -m hypotrek.experience` with `--into .` puts them into this project (skill hypotrek:explain-training); they",
        "then train together inside ONE run of your training script. Do not pick one of them, or drop one, by its score on a",
        "small validation set: that is mostly chance. All of this was learned on other data, so it is a guess here: compare it with today's model once.",
        "",
    ]
    for i, p in enumerate(order[:START_FROM], 1):
        e = p["elsewhere"]
        says = f"its own data: {p['own']:+.0%}" if p["own"] is not None else "its own gain is not logged"
        if e:
            says = f"on the data of other projects: {st.fmean(e):+.0%} on average, {min(e):+.0%} at worst ({len(e)} tests); {says}"
        lines += [f"{i}. **{p['name']}** (`{root.name}/{p['name']}`), {says}."]
        lines += [f"   Differs from its first version in: {_settings(p['changed'])}."]
    if len(order) > START_FROM:
        lines += ["", f"After these, in order: {', '.join(p['name'] for p in order[START_FROM:])}."]
    leaky = [p["name"] for p in projects if p["leaks"]]
    if leaky:
        lines += [
            "",
            f"Do not trust the scores of {', '.join(leaky)}: they also train on the validation data.",
        ]
    fragile = [p["name"] for p in projects if p["elsewhere"] and min(p["elsewhere"]) < 0]
    if fragile:
        lines += ["", f"Worse than its first version on some other data: {', '.join(fragile)}."]

    changes = single_changes([p for p in projects if not p["leaks"]], sign)
    if changes:
        good = [c for c in changes if c["median"] > 0][:CHANGES]
        bad = [c for c in reversed(changes) if c["median"] <= 0][:CHANGES]
        lines += ["", "## What single changes did", ""]
        lines += [
            "Only from runs that differ in nothing else. A change can still work differently together with others.",
            "",
        ]
        lines += ["| Setting | Change | Effect, median | Helped | Projects |", "|---|---|---|---|---|"]
        for c in good + bad[::-1]:
            row = [f"`{c['setting']}`", c["what"], f"{c['median']:+.1%}", f"{c['helped']} of {c['pairs']}"]
            lines.append("| " + " | ".join([*row, str(c["projects"])]) + " |")
    if len(order) > 1:
        has = {k.lower() for k in order[0]["changed"]}
        ideas: dict[str, list[str]] = {}
        for p in order[1 : IDEAS + 1]:
            for k, v in p["changed"].items():
                if k.lower() not in has:
                    ideas.setdefault(k, []).append(f"{json.dumps(v)} in {p['name']}")
        if ideas:
            lines += ["", f"## Ideas that {order[0]['name']} does not have", ""]
            lines += ["From the next best projects. Look in their `train.py` for how it is done.", ""]
            for k, where in sorted(ideas.items(), key=lambda x: -len(x[1]))[: 2 * IDEAS]:
                lines.append(f"- `{k}`: {'; '.join(where[:3])}")
    return "\n".join(lines) + "\n"


def inherit(
    folder: str | Path,
    metric: str,
    better: str,
    into: str | Path,
    count: int = START_FROM,
    command: str = COMMAND,
    predictions: str = "predictions.csv",
    column: str = "predicted",
    data: str = "data",
    known: dict[str, Any] | None = None,
) -> list[str]:
    """Put the first projects on the page into today's project, ready to be trained on its data."""
    from hypotrek import inherited

    root, to = Path(folder), Path(into)
    if (to / "inherited").exists():
        raise HypoTrekError(f"{to / 'inherited'} exists already. Remove it first to make it again.")
    chosen = rank(_read(root, metric, 1 if better == "higher" else -1, known))[:count]
    for p in chosen:
        shutil.copytree(
            root / p["name"], to / "inherited" / p["name"], ignore=shutil.ignore_patterns(*NOT_CODE)
        )
        recipe = to / "inherited" / p["name"] / "inherited_recipe.json"
        recipe.write_text(json.dumps(p["best"], indent=2), encoding="utf-8")
    names = [p["name"] for p in chosen]
    how = {"members": names, "command": command, "predictions": predictions, "column": column, "data": data}
    (to / "inherited" / "members.json").write_text(json.dumps(how, indent=2), encoding="utf-8")
    shutil.copyfile(inherited.__file__, to / "inherited.py")
    return names


def _known(folder: Path, places: list[Path]) -> dict[str, Any]:
    """How the projects did on other data: from the first of these files that exists, and newer from the projects."""
    out = next((x for p in places if isinstance(x := _json(p), dict)), {})
    found = {f.parent.name: _json(f) for f in sorted(folder.glob("*/elsewhere.json"))}
    return {**out, **{k: v for k, v in found.items() if isinstance(v, dict)}}


USE = """
Put into {into}: {names}, as inherited/ and inherited.py.
- They train INSIDE a run of your own training script, all at the same time. Together they cost ONE run, not one each.
- In the training script:  import inherited
      found = inherited.predict({names!r}, seed, {{"train.csv": train, "val.csv": val}}, [val, new], group=..., target=...)
      for_val, for_new = inherited.combine(found)
- Give each a setting that switches it on. Keep all of them in what you hand in, and add a model of your own as one more.
"""


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    p = argparse.ArgumentParser(
        prog="python -m hypotrek.experience", description="What earlier projects know"
    )
    p.add_argument("folder", help="A folder with one folder for each finished project")
    p.add_argument("--metric", required=True, help="The score in runs/log.jsonl that should improve")
    p.add_argument("--better", choices=("higher", "lower"), required=True)
    p.add_argument("--out", help="Also write the page to this file, such as brain/EXPERIENCE.md")
    p.add_argument(
        "--into", help="Also put the first projects into this project, as inherited/ and inherited.py"
    )
    p.add_argument("--count", type=int, default=START_FROM, help="How many projects --into takes")
    p.add_argument(
        "--command", default=COMMAND, help="How a project is trained: Python arguments, for --into"
    )
    a = p.parse_args(argv)
    out, into = Path(a.out) if a.out else None, Path(a.into or ".")
    places = [out.with_suffix(".json")] if out else []
    known = _known(Path(a.folder), [*places, into / "brain" / "EXPERIENCE.json"])
    try:
        text = page(a.folder, a.metric, a.better, known)
        names = inherit(a.folder, a.metric, a.better, into, a.count, a.command, known=known) if a.into else []
    except HypoTrekError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(known, indent=1), encoding="utf-8")
    print(text)
    if names:
        print(USE.format(into=into, names=names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
